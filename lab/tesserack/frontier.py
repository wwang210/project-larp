"""Frontier-based exploration planner (the poke.AI idea) over the RAM collision
grid, with a REGION-aware, exit-LEARNING map graph.

Unlike the RL policy - which optimises a local-novelty reward and, measured
across seeds, does not out-navigate random weights - this PLANS. Each step it
reads the whole current-map walkability grid from VMap and BFS-paths toward a
goal tile, then takes the first step of that path.

The hard case is a SPLIT map: Route 2 is one map id but Viridian Forest cuts it
into two disconnected halves - the south half borders Viridian City, the north
half borders Pewter - and a map-level graph cannot tell them apart, so a naive
planner loops between the forest and whichever half it re-enters. So the graph
node is (map, REGION), where region is the connected walkable component the
player is standing in (tesserack.frontier.connected_components). Two halves of
Route 2 are two different nodes even though they share a map id.

The planner LEARNS where each exit leads, since it cannot know which region an
exit lands in until it takes it: `_exit_dest` records `(node, exit_id) -> dest
node` the moment a crossing is detected. That learning window is deliberately
NARROW - "pending" is only set on the single button press that actually crosses
the exit (standing on the warp tile pressing into the door, or stepping off a
connection's edge), not during the many steps spent walking toward it - because
an earlier attempt at this (see the project's own notes) set "pending" too
early, during the whole approach, and a battle or a blocked step interrupting
that multi-step window corrupted the learned edge into a wrong destination.
Narrowing it to one press removes that failure mode.

Exit choice, in order: an exit whose RAM-declared destination map (no learning
needed) IS the forward target; a LEARNED route whose first hop leads toward a
node in the target map (promoted above plain untried exploration 2026-08-31 -
see _choose_goals's own comment at the tier assignment for the live bug this
fixes: an untried exit used to structurally outrank even a route to the goal
one hop away, regardless of distance, which meant set_target() could have
zero effect on where the planner actually went); any untried exit (fresh or
already-seen alike - ties within this tier go to the CLOSER candidate, not an
arbitrary discovery order, see bfs_distance); a route back to a node that
still has untried exits (systematic exploration); the current region's own
tile frontier; an untried exit to a map that is ALSO a checkpoint the story
has already moved past (see _choose_goals - this is what stops the planner
wandering into an already-superseded city instead of retrying a known lead);
and only as a last resort, an exit already known to lead somewhere already
seen.

The whole map grid, the warp table, and the connection table come straight from
RAM (StateReader.read_walkable_grid / read_warps / read_connections), so no
vision or SLAM is needed - the advantage of a RAM-based agent over a pixel one.
"""
import hashlib
import json
from collections import deque
from pathlib import Path

from .config import CHECKPOINTS
from .state import MAP_NAMES, Addresses

# Action name -> (dx, dy) in map coordinates (y grows downward).
DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

# Where the learned graph is cached between runs by default (see
# FrontierPlanner.save_cache/load_cache). Callers that want a different path
# (tests, throwaway scripts) pass one explicitly instead of using this.
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "data" / "planner_graph_cache.json"

# How many act() calls to spend waiting for VMap to finish switching to a newly
# entered map before giving up and caching whatever it reports (see act's
# mid-transition guard). Each wasted call advances only a few frames, and the
# measured settle time was ~30 frames, so this is comfortably generous while
# still bounded - a map that never validates costs a handful of steps once,
# not a hang.
GRID_SETTLE_TRIES = 20

# Frames to let pass before the FIRST walkable-grid read of a newly entered
# map, so VMap has finished switching away from the map just left. Measured
# directly against the emulator: arriving in Viridian Forest, the read was
# still the previous map's at 0 frames and correct by ~30. Paid once per map
# per run (the grid is cached), so a generous margin is essentially free.
GRID_SETTLE_FRAMES = 60


def _graph_cache_version() -> str:
    """Content hash of this file's own source.

    The learned graph (which tile connects to which region, which warp leads
    where) is pure ROM map topology - identical on every load of the same
    ROM, unlike a save state's playthrough-dependent script flags - so
    caching it across runs is fundamentally safe against the game itself
    ever changing. The real risk is OUR code changing: three separate real
    bugs were found and fixed in this exact exit-learning/priority logic in
    one session (see the module docstring), and a graph cached under an
    older, buggier version could encode wrong conclusions (e.g. "this exit
    leads nowhere" from before the exit-clustering fix) that a newer,
    correct planner would otherwise blindly trust. Tying the cache to a hash
    of this file means any change here invalidates it automatically - a
    spurious rebuild costs nothing (a fresh run is already fast), but a
    forgotten manual version bump could silently reintroduce exactly the
    class of bug this project keeps finding.
    """
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _tuplify(x):
    """Recursively turn JSON-decoded lists back into tuples. Every key and
    value in the learned graph - map ids, nodes (map, region), exit ids,
    region ids - is natively a tuple, which JSON has no type for and always
    decodes as a list."""
    if isinstance(x, list):
        return tuple(_tuplify(v) for v in x)
    return x


def bfs_first_step(walkable, start, goals, blocked=None, *, path_out=None):
    """4-connected BFS over `walkable` cells from `start` to the nearest cell in
    `goals`. Returns the action name for the FIRST step of the shortest path, or
    None if already on a goal or no goal is reachable. `blocked` is a set of
    (x, y, action) transitions known to fail in-game (ledges, objects, NPCs) even
    though the collision grid looks clear - those edges are not traversed."""
    if not goals or start in goals:
        return None
    blocked = blocked or set()
    prev = {start: None}
    q = deque([start])
    while q:
        cur = q.popleft()
        for name, (dx, dy) in DIRS.items():
            if (cur[0], cur[1], name) in blocked:
                continue
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in prev or nb not in walkable:
                continue
            prev[nb] = (cur, name)
            if nb in goals:
                # walk the path back to recover the first step from `start`
                node, first = nb, name
                path = [nb]
                while prev[node] is not None:
                    node, first = prev[node]
                    path.append(node)
                if path_out is not None:
                    path_out.extend(reversed(path))
                return first
            q.append(nb)
    return None


def bfs_distance(walkable, start, goals, blocked=None):
    """Shortest-path distance in tile-steps from `start` to the nearest cell in
    `goals`, or None if none is reachable. 0 if already on a goal.

    Used only to break ties between exit candidates that land in the SAME
    priority tier (see _choose_goals) by actual proximity, instead of an
    arbitrary discovery order - found live this session: standing just inside
    a forest having entered through its north gate, the south gate (equally
    "untried") sorted first purely by iteration order and the planner walked
    the ENTIRE forest to it instead of backing out the gate one step away.
    """
    if not goals:
        return None
    if start in goals:
        return 0
    blocked = blocked or set()
    dist = {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for name, (dx, dy) in DIRS.items():
            if (cur[0], cur[1], name) in blocked:
                continue
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in dist or nb not in walkable:
                continue
            dist[nb] = dist[cur] + 1
            if nb in goals:
                return dist[nb]
            q.append(nb)
    return None


def interaction_first_step(walkable, start, goals, npc_tiles, blocked):
    """Prefer any walking detour over talking to an unnecessary NPC."""
    import heapq
    queue = [(0, 0, start, None)]
    seen = set()
    order = 0
    while queue:
        cost, _, xy, first = heapq.heappop(queue)
        if xy in seen:
            continue
        seen.add(xy)
        if xy in goals:
            return first
        for action, (dx, dy) in DIRS.items():
            nb = (xy[0] + dx, xy[1] + dy)
            if nb in walkable and nb not in seen and (*xy, action) not in blocked:
                order += 1
                heapq.heappush(queue, (cost + 1 + (10000 if nb in npc_tiles else 0),
                                      order, nb, first or action))
    return None


def tile_frontier(walkable, visited_here):
    """Unvisited walkable cells adjacent to a visited walkable cell - the
    boundary of where the agent has already stepped, i.e. the classic frontier
    (here 'explored' means stepped-on, since RAM gives the whole grid up front)."""
    front = set()
    for (x, y) in visited_here:
        for dx, dy in DIRS.values():
            nb = (x + dx, y + dy)
            if nb in walkable and nb not in visited_here:
                front.add(nb)
    return front


def connected_components(walkable):
    """Map every walkable tile to a region id (the min tile of its 4-connected
    component). Two tiles share a region iff a walkable path joins them - which
    is exactly what distinguishes the two halves of a split map."""
    comp = {}
    for start in walkable:
        if start in comp:
            continue
        cells = []
        stack = [start]
        comp[start] = start
        while stack:
            c = stack.pop()
            cells.append(c)
            for dx, dy in DIRS.values():
                nb = (c[0] + dx, c[1] + dy)
                if nb in walkable and nb not in comp:
                    comp[nb] = start
                    stack.append(nb)
        cid = min(cells)
        for c in cells:
            comp[c] = cid
    return comp


def _cluster_tiles(tiles):
    """Partition `tiles` into 4-connected clusters.

    Used to split warp tiles that share a destination MAP id into the
    genuinely separate GATES they may actually be. A destination map id alone
    is not a reliable "same exit" signal: Viridian Forest's south and north
    warps both declare their destination as ROUTE 2 (re-entering Route 2 from
    either side lands on the same map id, just a different door - the exact
    thing a real WarpEvent's warpId disambiguates and read_warps() does not
    expose), yet they are two physically separate gates leading to Route 2's
    two DISCONNECTED regions. A single real gate's tiles (a 2-3 wide doorway)
    are always spatially contiguous, so clustering by adjacency keeps a true
    interchangeable row merged while splitting apart coincidental same-map-id
    collisions between unrelated gates. See _reachable_exits.
    """
    tiles = set(tiles)
    seen = set()
    clusters = []
    for start in tiles:
        if start in seen:
            continue
        seen.add(start)
        stack, cluster = [start], set()
        while stack:
            c = stack.pop()
            cluster.add(c)
            for dx, dy in DIRS.values():
                nb = (c[0] + dx, c[1] + dy)
                if nb in tiles and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        clusters.append(cluster)
    return clusters


def edge_tiles(full_walkable, region_tiles, d, bounds=None):
    """Tiles in `region_tiles` that sit on the TRUE boundary of the whole map in
    direction `d`, for a connection exit. Deliberately computed from the WHOLE
    map's extent, not the region's own local extreme: a region that is
    disconnected from the map's real edge (like Route 2's south half, which
    never reaches the northern border Viridian Forest sits behind) must not be
    offered a connection exit it cannot actually reach - taking the region's own
    min/max would wrongly treat its local edge as if it were the map boundary.

    `bounds` is the REAL playable rectangle (min_x, min_y, max_x, max_y). Pass
    it whenever it is known: the VMap grid `full_walkable` comes from carries a
    MAP_OFFSET-wide border of out-of-bounds padding on every side, so its own
    min/max is 7 tiles PAST the real edge in each direction. Deriving the
    boundary from the padded grid was a real, live-diagnosed bug: the planner
    aimed at a goal tile 7 tiles outside the map, so it never "arrived" on the
    edge to cross deliberately - it crossed incidentally, mid-approach, on an
    ordinary walking step. That left the crossing unlearned (see act's pending
    window), so the exit stayed forever "untried" and, being the nearest exit,
    was re-chosen every step: the agent ping-ponged between Route 2 and
    Viridian City for its entire task budget instead of walking to the
    Viridian Forest gate. Falls back to the padded extent when bounds is None
    so callers that have no dimensions (synthetic grids in tests) still work.
    """
    if not full_walkable or not region_tiles or not d:
        return set()
    dx, dy = d
    if bounds is not None:
        min_x, min_y, max_x, max_y = bounds
    else:
        min_x = min(x for x, _ in full_walkable)
        max_x = max(x for x, _ in full_walkable)
        min_y = min(y for _, y in full_walkable)
        max_y = max(y for _, y in full_walkable)
    if dx > 0:
        return {(x, y) for x, y in region_tiles if x == max_x}
    if dx < 0:
        return {(x, y) for x, y in region_tiles if x == min_x}
    if dy > 0:
        return {(x, y) for x, y in region_tiles if y == max_y}
    return {(x, y) for x, y in region_tiles if y == min_y}


class FrontierPlanner:
    """Stateful planner: accumulates a (map, region) exit graph and per-map
    walkability, and picks an action each step. One per run (like a Harness)."""

    def __init__(self):
        self._name_to_map = {name: bn for bn, name in MAP_NAMES.items()}
        self._grid_cache = {}            # map -> frozenset of walkable (x, y)
        self._terrain_cache = {}         # immutable directed ledge constraints
        self._bounds_cache = {}          # map -> real (min_x,min_y,max_x,max_y)
        self._grid_retry = {}            # map -> mid-transition read attempts
        self._grid_settled = set()       # maps already given their settle wait
        self._comp_cache = {}            # map -> {tile: region_id}
        self._visited = set()            # (bank, num, x, y) stepped on
        self._nodes_seen = set()         # (bank, num, region) entered
        self._exploration_visits = {}    # run-local fairness, never ROM knowledge
        self._node_exits = {}            # node -> set of exit_ids seen there
        self._exit_dest = {}             # (node, exit_id) -> dest node  LEARNED
        self._exit_dmap = {}             # (node, exit_id) -> RAM-declared dest map
        self._adj = {}                   # node -> {dest node: exit_id}  LEARNED
        self._pending = None             # (node, exit_id) - set ONLY on the
                                          # single press that crosses it
        self._cur_node = None
        # movement bookkeeping
        self._prev_xy = None
        self._last_dir = None            # last actual move dir, to walk a doorway
        self._blocked = set()            # (bank,num,x,y,action) moves that failed
        self._prev = None                # (map, xy, action, was_stepthrough)
        self._stall_key = None
        self._stall_count = 0
        self._cross_stall_key = None     # same idea, for EXIT-CROSSING presses -
        self._cross_stall_count = 0      # see act()'s use, kept separate from
                                          # the ordinary-walk counters above so
                                          # neither resets the other
        self._explicit_target = None     # (bank, num) override, e.g. an LLM task
        self._arrived_from = None        # node we entered the current map from
        self._arrived_at = None          # entry tile, retained while walking this map
        self._walking_path = []
        self._walking_key = None
        self._tile_target = None
        self._interaction_pending = None
        self._interaction_epoch = None
        self._exhausted_interactions = set()

    def _interaction_status(self, state, reader):
        """Do not reopen a completed, ineffective navigation conversation.

        Dialogue closing is owned by the harness. Reconsider an NPC after a
        map, inventory, story, or party change; never turn them into terrain.
        """
        epoch = ((state.map_bank, state.map_num), getattr(state, 'badges', 0),
                 tuple(sorted(getattr(state, 'items', {}).items())),
                 tuple(sorted(getattr(state, 'story_flags', {}).items())),
                 tuple((p.species_id, p.level, p.current_hp, p.moves)
                       for p in getattr(state, 'party', [])))
        if epoch != self._interaction_epoch:
            self._interaction_epoch = epoch
            self._exhausted_interactions.clear()
            self._interaction_pending = None
        pending = self._interaction_pending
        if pending is None:
            return False
        emu = getattr(reader, 'emu', None)
        locked = getattr(emu, 'navigation_ui_active', lambda: False)()
        if locked:
            self._interaction_pending = (pending[0], True)
            self._prev = None  # direction inputs during text are not walls
            return True
        if pending[1]:
            self._exhausted_interactions.add(pending[0])
        self._interaction_pending = None
        return False

    def _path_step(self, key, walkable, start, goals, blocked):
        """Keep a route through camera culling; replan at actual obstructions.

        NPC slots outside the camera disappear. Recomputing a shortest route
        on every frame can therefore alternate between two valid detours.
        A chosen route remains useful until its next edge is blocked, its
        destination changes, or the player leaves it (warp, ledge, etc.).
        """
        path = self._walking_path
        if (self._walking_key == key and path and path[-1] in goals
                and start in path):
            path = path[path.index(start):]
            if len(path) > 1 and path[1] in walkable:
                delta = (path[1][0] - start[0], path[1][1] - start[1])
                action = next((a for a, d in DIRS.items() if d == delta), None)
                if action and (*start, action) not in blocked:
                    self._walking_path = path
                    return action
        self._walking_path = []
        self._walking_key = key
        return bfs_first_step(walkable, start, goals, blocked,
                              path_out=self._walking_path)

    def set_target(self, bank: int, num: int, x=None, y=None):
        """Override the checkpoint-derived forward target with an explicit
        destination map - e.g. an LLM-issued `navigate` task names a place, not
        "whatever's forward on the checkpoint ladder"."""
        self._explicit_target = (bank, num)
        self._tile_target = (x, y) if x is not None and y is not None else None

    def invalidate_geometry(self, bank, num):
        """Refresh terrain after a confirmed event changes map collisions."""
        cur = (bank, num)
        for cache in (self._grid_cache, self._terrain_cache, self._comp_cache,
                      self._bounds_cache, self._grid_retry):
            cache.pop(cur, None)
        self._grid_settled.discard(cur)
        self._blocked = {edge for edge in self._blocked if edge[:2] != cur}
        self._walking_path = []
        self._walking_key = None

    def clear_target(self):
        self._explicit_target = None
        self._tile_target = None

    def forget_blocked_at(self, bank: int, num: int, x: int, y: int) -> int:
        """Drop every learned-blocked move recorded at one tile. Returns how
        many were dropped.

        For the caller to use after it clears a DIALOG. The two thresholds are
        in the wrong order: a block is learned after 2 consecutive failed
        presses (see act), but harness._navigate_step only calls
        _clear_stuck_dialog after 3 stuck steps - so whenever a text box is
        eating directional input, the edges get marked blocked BEFORE anything
        tries to clear the text. Only A/B advance text; directions do nothing
        against it, which is documented all over emulator.py.

        Measured 2026-09-04: a whiteout ends with "You scurried to a Pokemon
        Center!" on screen and the player placed at (7,4) in front of the
        counter. Three false blocks land there, the tile is boxed in (the
        counter row above is a real wall), and the run ends thrashing in the
        Pokemon Center - throwing away the free full heal the whiteout just
        granted. Walking to that same tile with no dialogue up exits cleanly
        in 5 steps, so the room is not a trap; the false blocks are.
        """
        before = len(self._blocked)
        self._blocked = {b for b in self._blocked
                         if not (b[0] == bank and b[1] == num
                                 and b[2] == x and b[3] == y)}
        return before - len(self._blocked)

    def has_visited_map(self, bank: int, num: int) -> bool:
        """Is `(bank, num)`'s walkable grid already known - to THIS planner,
        or to whichever prior run wrote the persisted cache this one loaded?
        Used by the harness to size a navigate task's step budget - a target
        the cache already has topology for is a short, informed hop, while a
        genuinely never-cached map can need real, bounded-but-substantial
        exploration on a cold cache (measured live 2026-08-23: a full
        early-game walk through an unwarmed border took 600-1600+ steps,
        well past the flat default task budget).

        Deliberately keyed on `_grid_cache`, not `_seen_maps()`/
        `_nodes_seen` - the latter is per-run state, NOT persisted by
        save_cache/load_cache (see its own docstring: "per-run/per-task
        state, not map knowledge"), so it would read every map as "unseen"
        on every fresh boot regardless of how much the persisted cache
        actually knows about it. `_grid_cache` IS persisted, so it reflects
        what the CACHE as a whole has learned, across every run that ever
        wrote to it - the actual question this method needs to answer."""
        return (bank, num) in self._grid_cache

    def has_known_route(self, bank: int, num: int) -> bool:
        """Is there a first-hop route, over the LEARNED graph, from the
        planner's CURRENT position to `(bank, num)`? A narrower, more
        precise question than has_visited_map(): a target map can have its
        own grid cached (from some earlier, unrelated approach - a
        different seed, a different session) while the path from HERE to
        it is still completely unlearned. Live-confirmed 2026-08-24:
        `navigate: Route 2` requested from Pallet Town's starting house,
        with Route 2's own grid already cached from a prior run, still
        needed ~600 steps of genuine trial-and-error through several
        intermediate maps (the rival's house, Oak's Lab, Route 1, Viridian
        City) before a route existed for THIS run - has_visited_map() alone
        can't see that, since it only checks the TARGET's own cache state,
        never the path's. False (not "no route exists yet") whenever
        `_cur_node` itself is unset, so a caller combining this with
        has_visited_map() via OR still falls back sanely before the very
        first navigate step of a run."""
        if self._cur_node is None:
            return False
        if (self._cur_node[0], self._cur_node[1]) == (bank, num):
            return True
        return self._route_toward_target_map(self._cur_node, (bank, num)) is not None

    # ---- persistence: see _graph_cache_version for why this is safe ------
    def save_cache(self, path=DEFAULT_CACHE_PATH) -> None:
        """Write the learned graph to `path` as JSON, tagged with this code's
        own content hash (see _graph_cache_version). Only the pure map-
        topology structures are saved - _visited/_cur_node/_pending/
        _explicit_target/_blocked are per-run/per-task state, not map
        knowledge, and are deliberately left out.

        _blocked belongs in that per-run list even though it looks like map
        knowledge, and used to be saved here. It is NOT a fact about the
        ROM: an entry is added after just two consecutive failed presses
        (see act()), which a transient condition produces routinely - an NPC
        standing on the tile, a text box eating the presses, the ~16-frame
        lag before a move shows up in RAM. Persisting those made a momentary
        stall a permanent, cross-run "this tile is impassable in this
        direction", and since nothing ever removes an entry the set only
        ever grew. Measured 2026-09-02: 12 entries on a fresh cache vs 85 on
        one a handful of runs old (65 of them inside Pewter City buildings
        the agent had wandered into and stalled in), and the poisoned cache
        cost 2 checkpoints of story depth on a fixed seed - the same
        navigate task that finishes in ~181 steps on a fresh cache never
        completed at all in 565. Note _graph_cache_version does NOT catch
        this: the poison accrues within a single code version.

        Keeping it per-run preserves what it was actually built for -
        stopping an exit-crossing oscillation *within* a run (see act() and
        _exit_step_dir) - while dropping the cross-run accumulation, which
        was never the point."""
        data = {
            "version": _graph_cache_version(),
            "grid_cache": {
                json.dumps(m): sorted(tiles) for m, tiles in self._grid_cache.items()
            },
            "comp_cache": {
                json.dumps(m): {json.dumps(tile): region for tile, region in comps.items()}
                for m, comps in self._comp_cache.items()
            },
            # Must be persisted alongside grid_cache: a cached map never
            # re-reads the grid, so without this the real map bounds would be
            # unknown on a cache hit and edge_tiles would silently fall back to
            # the padded extent (see its docstring).
            "bounds_cache": {
                json.dumps(m): list(b) for m, b in self._bounds_cache.items()
            },
            "terrain_cache": {json.dumps(m): sorted(edges)
                              for m, edges in self._terrain_cache.items()},
            "node_exits": {
                json.dumps(node): sorted(exits) for node, exits in self._node_exits.items()
            },
            "exit_dest": {
                json.dumps([node, eid]): dest
                for (node, eid), dest in self._exit_dest.items()
            },
            "adj": {
                json.dumps(node): {json.dumps(dest): eid for dest, eid in edges.items()}
                for node, edges in self._adj.items()
            },
        }
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    def load_cache(self, path=DEFAULT_CACHE_PATH) -> bool:
        """Load a previously-saved graph if `path` exists AND its version
        matches this code's own hash. Returns True if loaded, False
        otherwise (absent file, unreadable file, or version mismatch) - in
        every False case the planner is left exactly as a fresh one, since
        this is only ever called right after construction. Never raises: a
        corrupt or foreign cache file should degrade to "start fresh", not
        crash the run."""
        p = Path(path)
        if not p.exists():
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if data.get("version") != _graph_cache_version():
            return False
        self._grid_cache = {
            _tuplify(json.loads(m)): frozenset(_tuplify(t) for t in tiles)
            for m, tiles in data.get("grid_cache", {}).items()
        }
        self._comp_cache = {
            _tuplify(json.loads(m)): {
                _tuplify(json.loads(tile)): _tuplify(region) for tile, region in comps.items()
            }
            for m, comps in data.get("comp_cache", {}).items()
        }
        self._bounds_cache = {
            _tuplify(json.loads(m)): tuple(b)
            for m, b in data.get("bounds_cache", {}).items()
        }
        self._terrain_cache = {
            _tuplify(json.loads(m)): {tuple(edge) for edge in edges}
            for m, edges in data.get('terrain_cache', {}).items()
        }
        self._node_exits = {
            _tuplify(json.loads(node)): {_tuplify(eid) for eid in exits}
            for node, exits in data.get("node_exits", {}).items()
        }
        self._exit_dest = {}
        for k, dest in data.get("exit_dest", {}).items():
            node, eid = _tuplify(json.loads(k))
            self._exit_dest[(node, eid)] = _tuplify(dest)
        self._adj = {
            _tuplify(json.loads(node)): {
                _tuplify(json.loads(dest)): _tuplify(eid) for dest, eid in edges.items()
            }
            for node, edges in data.get("adj", {}).items()
        }
        # A "blocked" key is deliberately NOT read, even when the file has
        # one. Older caches (and any written before 2026-09-02) carry an
        # accumulated set that is actively harmful to trust - see
        # save_cache's docstring for the measurement. Ignoring it rather
        # than migrating the file means an existing poisoned cache heals
        # itself on the next load: the stale entries are dropped here, and
        # the next save_cache stops writing them back.
        self._blocked = set()
        return True

    # ---- LLM visibility: a short digest of what this planner has learned -
    def graph_digest(self, max_edges: int = 6) -> str:
        """A short, factual summary of map connections the planner has
        actually confirmed by crossing them (this run, or a prior one if
        loaded - see load_cache), for the LLM's prompt: today it has NO
        visibility into what's already been explored (observed live: after
        `navigate: Pewter City` failed, the LLM re-suggested `navigate:
        Route 22` three times running, with no way to know the planner had
        already been there). Empty string if nothing has been learned yet
        (e.g. the very first task of a run) - callers should skip the
        section entirely rather than print nothing useful.

        Deliberately reports plain FACTS (which maps connect to which)
        rather than a derived judgment like "dead end". An earlier version
        tried exactly that and got it wrong twice: first it called a
        necessary INTERMEDIATE hop a dead end just because it wasn't the
        literal final target map; fixing that by checking further learned
        hops toward the target still broke, because `_forward_target()` can
        silently shift out from under the check (it auto-clears on arrival
        and falls back to the next story checkpoint) - so "leads toward the
        target" is a moving target itself, not a stable fact to classify
        against. A WRONG "dead end" claim actively misleads the LLM, which
        is worse than no information at all; reporting the plain edges lets
        the LLM reason over real facts instead of trusting a fallible label.

        Deliberately terse for the same prompt-budget reason as elsewhere in
        this module - see Planner._build_prompt's MAP KNOWLEDGE section.
        """
        seen_edges = []
        for (node, _eid), dest in self._exit_dest.items():
            src_map, dest_map = node[:2], dest[:2]
            if dest_map == src_map:
                continue  # same-map region hop, not informative to name
            src_name = MAP_NAMES.get(src_map, f"MAP {src_map[0]}.{src_map[1]}")
            dest_name = MAP_NAMES.get(dest_map, f"MAP {dest_map[0]}.{dest_map[1]}")
            edge = f"{src_name} -> {dest_name}"
            if edge not in seen_edges:
                seen_edges.append(edge)
        if not seen_edges:
            return ""
        return "Confirmed map connections so far: " + "; ".join(seen_edges[:max_edges]) + "."

    # ---- progression target ---------------------------------------------
    def _seen_maps(self):
        return {(n[0], n[1]) for n in self._nodes_seen}

    def _forward_target(self):
        """(bank, num) of the current goal: an explicit override if set, else
        the next progression map after the furthest reached."""
        if self._explicit_target is not None:
            return self._explicit_target
        seen = self._seen_maps()
        map_cps = [(i, self._name_to_map.get(cp["map_visited"]))
                   for i, cp in enumerate(CHECKPOINTS) if cp.get("map_visited")]
        frontier = -1
        for i, bn in map_cps:
            if bn is not None and bn in seen:
                frontier = i
        for i, bn in map_cps:
            if i > frontier and bn is not None and bn not in seen:
                return bn
        return None

    # ---- regions & exits ------------------------------------------------
    def _region(self, cmap, px, py):
        comps = self._comp_cache.get(cmap)
        return comps.get((px, py)) if comps else None

    def _reachable_exits(self, region_tiles, walkable, warps, conns, bounds=None):
        """Exits leaving the CURRENT region: (exit_id, goal_tiles, dest_map). A
        warp exit is keyed by its DESTINATION map AND a spatial cluster of warp
        tiles reaching it (see _cluster_tiles) - a gate is often a row of
        interchangeable warp tiles, and committing to one specific tile can
        land on a corner that will not open, so contiguous tiles to the same
        destination stay merged into one exit. Clustering (rather than
        grouping by destination map alone) matters because two PHYSICALLY
        SEPARATE gates can coincidentally declare the same destination map id
        (Viridian Forest's south and north warps both say "Route 2", since
        re-entering it from either side is the same map, just a different
        door) - merging those would treat them as one interchangeable choice
        and let BFS bounce back through whichever is nearest, never trying the
        other. A connection exit is keyed by its compass direction and reached
        at the region's tiles on the map's TRUE boundary that way (see
        edge_tiles)."""
        exits = []
        warp_dests = {}
        for b, n, wx, wy in warps:
            if (wx, wy) in region_tiles:
                warp_dests.setdefault((b, n), set()).add((wx, wy))
        for dmap, tiles in warp_dests.items():
            for cluster in _cluster_tiles(tiles):
                exits.append((("W", dmap, min(cluster)), cluster, dmap))
        for d, b, n in conns:
            edge = edge_tiles(walkable, region_tiles,
                              Addresses.CONNECTION_DIR.get(d), bounds)
            if edge:
                exits.append((("C", d), edge, (b, n)))
        return exits

    def _has_untried(self, node):
        return any((node, eid) not in self._exit_dest
                   for eid in self._node_exits.get(node, ()))

    def _route_to_untried(self, node):
        """First-hop exit_id toward a fairly selected KNOWN node with an
        untried exit, over the LEARNED node graph - turns local exploration
        into systematic exploration: once a region's own exits are all tried,
        go back (re-taking tried exits) to somewhere new to try."""
        prev = {node: None}
        q = deque([node])
        candidates = []
        while q:
            nd = q.popleft()
            if nd != node and self._has_untried(nd):
                candidates.append(nd)
            for dest, eid in self._adj.get(nd, {}).items():
                if dest not in prev:
                    prev[dest] = (nd, eid)
                    q.append(dest)
        if not candidates:
            return None
        # A nearby region can retain an inaccessible/untried exit forever.
        # Distance alone repeatedly sends Mt. Moon back to Route 4 west.
        # Prefer the least revisited candidate, with BFS distance as the tie
        # breaker. Counts change only on entry, so walking cannot flip goals.
        found = min(candidates, key=lambda nd: self._exploration_visits.get(nd, 0))
        nd, first = found, None
        while prev[nd] is not None:
            nd, first = prev[nd]
        return first

    def _route_toward_target_map(self, node, target_map):
        """First-hop exit_id over the LEARNED graph toward any KNOWN node whose
        map is `target_map`. Multi-hop forward progress once enough of the
        graph has been learned (the direct-hop case in _choose_goals covers
        the single-hop, no-learning-needed case)."""
        if target_map is None:
            return None
        prev = {node: None}
        q = deque([node])
        found = None
        while q:
            nd = q.popleft()
            if nd != node and (nd[0], nd[1]) == target_map:
                found = nd
                break
            for dest, eid in self._adj.get(nd, {}).items():
                if dest not in prev:
                    prev[dest] = (nd, eid)
                    q.append(dest)
        if found is None:
            return None
        nd, first = found, None
        while prev[nd] is not None:
            nd, first = prev[nd]
        return first

    def _checkpoint_frontier_idx(self) -> int:
        """Index (position in CHECKPOINTS) of the furthest-along checkpoint map
        the agent has stood on somewhere this run. -1 if none.

        Used only to recognise a checkpoint map that is BEHIND this frontier -
        see _choose_goals. Deliberately mirrors _forward_target's own frontier
        computation rather than sharing it: that method needs the checkpoint
        just past the frontier; this needs the frontier index itself."""
        seen = self._seen_maps()
        frontier = -1
        for i, cp in enumerate(CHECKPOINTS):
            bn = self._name_to_map.get(cp.get("map_visited"))
            if bn is not None and bn in seen:
                frontier = i
        return frontier

    def _choose_goals(self, node, exits, walkable, region_tiles, player_pos):
        """Ordered (exit_id | None, goal_tiles) candidates, best first (see the
        module docstring for the priority order).

        A never-yet-seen exit whose destination is a CHECKPOINT map already
        behind the progress frontier is demoted near the bottom, not treated
        as ordinary "fresh ground" - found live this session: after bouncing
        out of a dead-end branch of a split map (Route 2's south region,
        having just learned its only local exit loops back to a forest region
        that still has an unexplored OTHER exit toward Pewter), an untried
        exit south into VIRIDIAN CITY - a checkpoint already satisfied earlier
        in the run - ranked as ordinary "fresh ground" and outranked going
        back through the (now "tried") forest exit toward the target, so the
        planner wandered off into an unrelated, already-superseded area for
        its whole task budget instead of returning to the forest.

        The check is restricted to exits whose destination MAP has not been
        seen AT ALL this run (dmap not in _seen_maps()): Route 2 itself is
        ALSO a checkpoint map behind the frontier once Viridian Forest has
        been reached, but its own map id is already partially seen (the south
        half) - demoting it by map id alone would wrongly suppress the
        forest's forward exit into Route 2's UNSEEN north half, which is
        exactly the split-map case this planner exists to solve. Region-level
        "behind-ness" cannot be known in advance (that is what the split-map
        problem IS), so this only ever fires for a map that is a total
        stranger to this run so far.

        "Fresh, unseen" and "untried, already-seen" exits share ONE tier
        (rather than fresh always beating seen): a THIRD live bug found this
        session was entering a forest through its north gate and, needing to
        leave again, choosing the south gate over the north one it had just
        used - the south gate's destination map happened to be unseen and so
        outranked the (already-seen) north gate regardless of the fact that
        the north gate was one step away and the south gate was the entire
        forest's length away. Within a tier, `bfs_distance` breaks the tie by
        actual proximity, so retracing a one-step-away known door beats
        trekking to a nominally "fresher" one - novelty is not a reliable
        proxy for correctness once there IS a concrete distance to compare.
        """
        target = self._forward_target()
        cp_idx = {}
        for i, cp in enumerate(CHECKPOINTS):
            bn = self._name_to_map.get(cp.get("map_visited"))
            if bn is not None:
                cp_idx[bn] = i
        frontier_idx = self._checkpoint_frontier_idx()
        by_id = {eid: tiles for eid, tiles, _ in exits}

        # "The door back the way we came." Re-entering the node we just left
        # is not exploration - its destination is the one place already known
        # for certain - yet it is usually the CLOSEST exit, so the untried
        # tier's distance tie-break picks it every time.
        #
        # Live: entering Viridian Forest from its south gate with Pewter as
        # the target, both forest gates are untried and the south one (just
        # walked through) sits at distance 0 against the north gate's 139, so
        # the agent bounced gate->forest->gate for its entire budget and never
        # crossed the forest to the north gate that actually reaches Pewter.
        #
        # The exception is load-bearing, not a hedge: sometimes going back IS
        # right, when the place we came from is itself the way to the target.
        # That is a real, separately-tested case (backing out a near gate
        # toward the goal instead of trekking a whole forest to a merely
        # fresher one), and a purely structural "never backtrack" rule breaks
        # it. So the demotion is skipped when the node we came from is KNOWN
        # to have an exit whose RAM-declared destination is the target itself
        # - i.e. going back is a real lead, not a retreat. Everything here is
        # already-collected fact (`_node_exits` + `_exit_dmap` for a node we
        # have stood in), no guessing.
        #
        # Demoted, never excluded: with nothing else reachable it is still
        # taken, just after every genuine lead.
        arrived_door = None
        src = self._arrived_from
        if src is not None and src[:2] != node[:2] and not any(
                self._exit_dmap.get((src, e)) == target
                for e in self._node_exits.get(src, ())):
            # Several stairs can all name the same destination MAP while
            # leading to different regions. The first matching map is not
            # necessarily the entrance we used (Mt. Moon B2F: 31,11 versus
            # 25,21). Match the observed arrival tile, allowing the one-tile
            # automatic step a doorway can take, and decline ambiguous ties.
            arrival = self._arrived_at
            if arrival is not None:
                candidates = []
                for eid, tiles, dmap in exits:
                    if dmap == src[:2] and tiles:
                        distance = min(abs(x - arrival[0]) + abs(y - arrival[1])
                                       for x, y in tiles)
                        if distance <= 1:
                            candidates.append((distance, eid))
                candidates.sort()
                if candidates and (len(candidates) == 1
                                   or candidates[0][0] < candidates[1][0]):
                    arrived_door = candidates[0][1]

        scored = []
        for eid, tiles, dmap in exits:
            tried = (node, eid) in self._exit_dest
            unseen = dmap not in self._seen_maps()
            on_ladder = dmap in cp_idx
            # A CONNECTION back to an already-seen checkpoint map STRICTLY
            # behind the frontier is backward travel, and is demoted too. The
            # unseen-only rule above could not catch this, which is why it took
            # the natural save to expose: starting from a hand-built Route 2
            # state, Viridian City was a stranger and the unseen rule
            # suppressed it, but a real playthrough walks THROUGH Viridian City
            # to reach Route 2, leaving it seen - so the demotion went silent
            # and the nearest exit (the connection straight back down into it)
            # won every step.
            #
            # Restricted to connections on purpose: the split-map reasoning
            # above is about WARPS whose destination map is only PARTIALLY seen
            # (Viridian Forest's gates lead back to "Route 2", whose unseen
            # north half is the whole point of this planner), and demoting
            # those by map id would re-break exactly that case. A strict `<`
            # likewise leaves a connection into the frontier map itself alone.
            behind = ((unseen and on_ladder and cp_idx[dmap] <= frontier_idx)
                      or (not unseen and eid[0] == "C" and on_ladder
                          and cp_idx[dmap] < frontier_idx))
            # A direct hop to the goal - but under the pure checkpoint-
            # ladder fallback (no explicit task from the LLM), "the goal"
            # means ANY checkpoint still ahead of the frontier, not only
            # the SPECIFIC next one in CHECKPOINTS' list order. Live bug
            # (2026-08-31): _forward_target()'s fallback mechanically named
            # VIRIDIAN FOREST the target purely because it precedes PEWTER
            # CITY in the list, even though the current position already
            # had a plain, direct route to PEWTER CITY (a LATER checkpoint,
            # confirmed against the real ROM) - so a real, later checkpoint
            # one hop away lost to a mechanically "correct" but unnecessary
            # earlier one, forcing an unneeded detour. Deliberately NEVER
            # widened when an explicit target is set (an LLM-issued
            # navigate task): the LLM may deliberately want a specific
            # intermediate stop that isn't a checkpoint at all (healing,
            # buying items), and second-guessing that would defeat the
            # whole point of it being explicit.
            ahead_of_frontier = (self._explicit_target is None
                                 and dmap in cp_idx and cp_idx[dmap] > frontier_idx)
            if dmap == target or ahead_of_frontier:
                pr = 0                              # direct hop to the goal
            elif eid == arrived_door:
                pr = 6                              # the door directly behind us
            elif behind:
                pr = 6                              # fresh, but a superseded checkpoint map
            elif not tried:
                pr = 3                              # untried (fresh or already-seen alike)
            else:
                pr = 7                              # tried, revisit only if desperate
            scored.append((pr, eid, tiles))

        # A known route to the actual target (pr=1) outranks merely-untried
        # local exploration (pr=3, just above) - NOT the other way around, as
        # this used to be numbered. Live finding, 2026-08-31
        # (battle_stress_run.py): feeding the planner an explicit forward
        # target via set_target() had ZERO effect on a real stall, because
        # the untried tier structurally always won regardless of distance -
        # a known route one hop away lost to an untried, wholly irrelevant
        # door three hops away every single time, since scored.sort() below
        # compares TIER before it ever looks at distance. Synthetic repro:
        # test_choose_goals_prefers_a_known_route_to_target_over_an_untried_
        # exit (tests/test_regressions.py). Deliberately still BELOW pr=0
        # (a direct hop straight to the target beats routing through an
        # intermediate node) and still ABOVE _route_to_untried/tile_frontier/
        # arrived_door/tried below - untried exploration remains the right
        # move whenever no route to the target is known yet at all (multi is
        # None then, and this tier simply doesn't exist for that step).
        multi = self._route_toward_target_map(node, target)
        if multi is not None and multi in by_id:
            scored.append((1, multi, by_id[multi]))

        route = self._route_to_untried(node)
        if route is not None and route in by_id:
            scored.append((4, route, by_id[route]))

        here = {(x, y) for (b, n, x, y) in self._visited if (b, n) == node[:2]}
        front = tile_frontier(walkable, here)
        if front:
            scored.append((5, None, front))

        def dist_key(item):
            pr, eid, tiles = item
            if tiles is None:
                return (pr, 0)
            d = bfs_distance(walkable, player_pos, tiles)
            return (pr, d if d is not None else float("inf"))

        scored.sort(key=dist_key)
        return [(eid, tiles) for _, eid, tiles in scored]

    def _exit_step_dir(self, exit_id, px, py, walkable, blocked_here=frozenset()):
        """The button that actually crosses an exit we have arrived on: for a
        connection, its compass direction (walk off the edge); for a warp, the
        door - a neighbour off the walkable map - since walking sideways across
        a row of warp tiles never triggers the warp.

        `blocked_here` is `act`'s learned set of (px, py, action) presses
        already PROVEN to not move the player from this exact tile (two
        identical no-move presses of the same edge - see `act`'s stall
        detection). Consulting it here matters specifically for a warp with
        no wall-adjacent neighbor at all - an indoor staircase/ladder/hole
        sitting on open floor on every side - where the primary search below
        finds nothing and falls back to `_last_dir`, a guess with no reason
        to be the stairs' real trigger direction. Without this, a wrong guess
        repeats forever: `_last_dir` only updates on an actual position
        change, so a doomed press that never moves the player never lets the
        planner try anything else - live-confirmed stuck 130+ steps standing
        on the exact goal tile. Skipping known-blocked presses lets each
        retry rule out one more direction instead of repeating the same one."""
        if exit_id is not None and exit_id[0] == "C":
            # The compass direction itself is RAM-declared, not a guess - but
            # that only guarantees it's the direction that OUGHT to cross the
            # border, not that pressing it from THIS exact tile actually
            # will (a stale/mis-bounded edge_tiles read, an obstacle, or
            # simply not being precisely on the true boundary tile can all
            # make it fail). Unlike the warp case there is no second
            # direction worth trying instead - so once this exact press is
            # proven not to move the player, give up on THIS exit (return
            # None) rather than returning the same doomed direction forever.
            # The caller's exit-selection loop then falls through to try a
            # different exit/goal instead of repeating this one - live-
            # confirmed necessary: found stuck 50+ steps pressing the same
            # connection direction from a tile it never actually crossed.
            d = Addresses.CONNECTION_DIR.get(exit_id[1])
            for name, step in DIRS.items():
                if step == d:
                    return None if (px, py, name) in blocked_here else name
            return None
        door = None
        for name, (dx, dy) in DIRS.items():
            if (px, py, name) in blocked_here:
                continue
            if (px + dx, py + dy) not in walkable:
                door = name
                if self._last_dir == (dx, dy):
                    break                    # prefer the door we are facing
        if door is None and self._last_dir:
            for name, step in DIRS.items():
                if step == self._last_dir and (px, py, name) not in blocked_here:
                    door = name
                    break
        if door is None:
            # No wall-adjacent neighbor found (or every candidate is already
            # known-blocked) - cycle through whatever direction here is NOT
            # yet known-blocked, so a stairs-like exit that keeps failing
            # eventually tries every direction instead of freezing on one.
            for name in DIRS:
                if (px, py, name) not in blocked_here:
                    door = name
                    break
        return door

    # ---- main step ------------------------------------------------------
    def act(self, state, state_reader):
        cur = (state.map_bank, state.map_num)
        px, py = state.player_x, state.player_y
        if self._interaction_status(state, state_reader):
            return None
        self._visited.add((cur[0], cur[1], px, py))
        # An explicit target is reached once we stand on its map; clear it so a
        # stale target doesn't linger and pull the planner back after the
        # caller moves on to a different task (checkpoint-forward exploration
        # resumes automatically since _forward_target falls through when unset).
        if self._explicit_target is not None and cur == self._explicit_target:
            self._explicit_target = None

        if self._prev_xy is not None and self._prev_xy != (px, py):
            self._last_dir = ((px > self._prev_xy[0]) - (px < self._prev_xy[0]),
                              (py > self._prev_xy[1]) - (py < self._prev_xy[1]))
        # Learn a blocked transition from failed moves (two consecutive no-move
        # presses of the same edge - the first press only turns the character).
        #
        # A failed EXIT-CROSSING press (step_through=True) is learned the
        # SAME way, via its own counter: an indoor warp with no wall-adjacent
        # neighbor (a staircase on open floor) guesses its trigger direction
        # in _exit_step_dir, and a wrong guess needs to become learnable the
        # same way a wall bump does, or _exit_step_dir has nothing to skip
        # and repeats the identical doomed press forever - live-confirmed
        # stuck 130+ steps standing on the goal tile, in a run that inherited
        # another run's persisted graph cache (see the memory writeup this
        # session).
        #
        # CRITICAL: a failed crossing press does not always leave the player
        # standing still. Live-confirmed (Viridian City School, 2026-08-23):
        # a warp whose goal-tile computation is subtly wrong can have its
        # "crossing" press just walk the player normally to an adjacent tile
        # - `pxy != (px, py)` - without the map ever changing. The original
        # `pxy == (px, py)` guard treated that as a non-event (not a stall,
        # so never learned), and the exit stayed "untried" forever - a
        # PERFECT, endless 2-tile round trip (attempt the crossing, walk to
        # the neighbor tile, path back, attempt again), invisible to every
        # earlier fix here because none of them required the player to
        # actually stay put. The correct criterion for a step_through press
        # is not "did the player move" but "did the MAP change" - reaching
        # this code at all with `pstep` set and `pmap == cur` already proves
        # the crossing failed (a genuine crossing changes `cur` to the
        # destination map before this ever runs), so count every such press
        # regardless of local movement. Kept as a separate counter from the
        # ordinary-walk one purely so an interleaving of the two kinds of
        # press can't reset each other's count.
        if self._prev is not None:
            pmap, pxy, paction, pstep = self._prev
            if paction in DIRS and pmap == cur:
                if pstep:
                    key = (cur, pxy[0], pxy[1], paction)
                    if key == self._cross_stall_key:
                        self._cross_stall_count += 1
                    else:
                        self._cross_stall_key, self._cross_stall_count = key, 1
                    if self._cross_stall_count >= 2:
                        self._blocked.add((cur[0], cur[1], pxy[0], pxy[1], paction))
                elif pxy == (px, py):
                    key = (cur, px, py, paction)
                    if key == self._stall_key:
                        self._stall_count += 1
                    else:
                        self._stall_key, self._stall_count = key, 1
                    if self._stall_count >= 2:
                        self._blocked.add((cur[0], cur[1], px, py, paction))
                else:
                    # An ordinary walk that succeeded (moved somewhere new).
                    # Reset ONLY the ordinary-walk counter here - NOT
                    # cross_stall too. Live-confirmed this was a real bug:
                    # a retry cycle naturally interleaves a crossing attempt
                    # with an UNRELATED successful walk in between (e.g.
                    # "attempt the crossing" -> "path back toward the goal
                    # tile" -> "attempt again") - resetting cross_stall on
                    # every such walk meant it could never reach its 2-press
                    # threshold, since the very next real walk always wiped
                    # it first. cross_stall already resets itself correctly
                    # when a DIFFERENT key shows up (see the `else:` two
                    # branches up), which is the only reset it actually
                    # needs.
                    self._stall_key, self._stall_count = None, 0

        warps = state_reader.read_warps()
        conns = state_reader.read_connections()
        if cur not in self._grid_cache:
            g = state_reader.read_walkable_grid()
            # MID-TRANSITION GUARD. On the frame the player arrives through a
            # warp, VMap still describes the map they just LEFT - measured
            # directly, arriving in Viridian Forest: the read on the arrival
            # frame returned xsize=30 ysize=26 / 702 tiles (the gate building
            # it came from), and only ~30 frames later the real forest,
            # xsize=69 ysize=83 / 3602 tiles. Since a map's grid is read ONCE
            # and cached for the whole run, caching that frame poisons the map
            # permanently: the planner's "Viridian Forest" was the gate's tiny
            # layout, so the forest appeared to have exactly ONE exit (the
            # south gate it walked in through) and its real NORTH gate at
            # (5,9) - the only way to Pewter City - was invisible all run.
            # That is why `navigate: Pewter City` failed 0/7 attempts across
            # the whole multi-seed measurement.
            #
            # The check is dimensional, deliberately NOT "is the player's tile
            # walkable": a player arriving ON a warp tile frequently reads as
            # collision-blocked (see the warp-tile note just below), so that
            # test would false-positive exactly when it matters. Coordinates
            # cannot lie the same way - if the player's own position does not
            # fit inside the map the read claims to describe, the read is
            # describing a different map. Bounded so a genuinely odd map can
            # never deadlock the planner: after GRID_SETTLE_TRIES it accepts
            # whatever it gets, which is simply the old behaviour.
            # The dimensional check alone is only half the story: it catches a
            # SMALL stale map (the gate's 30x26 while standing at the forest's
            # (29,62)), but NOT the mirror case. Walking forest -> gate, the
            # stale dims are the forest's LARGE ones, which comfortably contain
            # the player's new position, so the read passes the check while
            # still describing the wrong map - measured live: the north gate
            # inherited the forest's grid and region id and ended up with only
            # ONE exit (back to the forest), stranding the agent there for 300+
            # steps after it had finally crossed the forest.
            #
            # Nothing in the read distinguishes "stale dims that happen to fit"
            # from "correct dims", and waiting for two consecutive reads to
            # agree does not help either - during a transition VMap reports the
            # OLD map steadily, so agreeing reads agree on the stale value. The
            # only reliable signal is elapsed time, and it was measured
            # directly: ~30 frames. So spend a generous fixed settle before the
            # first read of a newly-entered map. This costs a fraction of a
            # second ONCE per map per run (the grid is cached afterwards), and
            # buys a correct map instead of a permanently wrong one.
            emu = getattr(state_reader, "emu", None)
            if emu is not None and cur not in self._grid_settled:
                emu.step(GRID_SETTLE_FRAMES)
                self._grid_settled.add(cur)
                g = state_reader.read_walkable_grid()
            off = Addresses.MAP_OFFSET
            fits = bool(g) and (0 <= px < g[1] - 2 * off
                                and 0 <= py < g[2] - 2 * off)
            if not fits:
                tries = self._grid_retry.get(cur, 0) + 1
                self._grid_retry[cur] = tries
                if tries <= GRID_SETTLE_TRIES:
                    # Take no action: the caller advances a few frames on a
                    # None action, which is exactly the settling this needs.
                    # _pending is deliberately left alone - the crossing that
                    # brought us here is still resolving, the same way the
                    # region-is-None path below already defers it.
                    self._prev_xy = (px, py)
                    self._prev = (cur, (px, py), None, False)
                    return None
            self._grid_retry.pop(cur, None)
            wk = frozenset(g[0]) if g else frozenset()
            # A warp's own tile can carry a collision bit even though it is
            # plainly steppable - that is how you trigger it. VERIFIED: a
            # forest entrance tile the player was observed standing on read
            # collision-blocked from read_walkable_grid, but only on warps
            # leading back the way the player already came (the door's
            # "already open / behind you" side likely uses a different
            # metatile with its own, unrelated collision flag). Force every
            # warp tile walkable regardless, so BFS can path onto it and the
            # region it belongs to is computed correctly; this adds ONLY the
            # warp tile's own coordinate, never anything past it, so the
            # off-map tile beyond the door - what _exit_step_dir's "which
            # neighbour is not walkable" door-finding depends on - is untouched.
            wk = wk | {(wx, wy) for _, _, wx, wy in warps}
            # The REAL playable rectangle, for edge_tiles AND the fix just
            # below. read_walkable_grid returns the VMap's own (xsize,
            # ysize), which include a MAP_OFFSET-wide border on EACH side,
            # and reports tiles shifted into player map coordinates - so
            # real map coords run 0 .. size - 2*MAP_OFFSET - 1.
            bounds = None
            if g:
                off = Addresses.MAP_OFFSET
                bounds = (0, 0, g[1] - 2 * off - 1, g[2] - 2 * off - 1)
                self._bounds_cache[cur] = bounds
            # NOTE (2026-08-18): a block here used to force each connection's
            # entire true-boundary row/column walkable, to work around Pallet
            # Town's cached grid "never containing (12, 0)", the tile Route 1's
            # connection lands on. That was treating a SYMPTOM: the real cause
            # was the mid-transition read above, which cached a different map's
            # grid entirely. With that fixed the workaround is unnecessary, and
            # it was actively risky - forcing a whole row walkable can bridge
            # two areas a fence or ledge deliberately separates, inventing BFS
            # routes the agent cannot walk. Removed and re-verified live: the
            # Pallet <-> Route 1 oscillation stays fixed, and the Pewter route
            # still works, on the root-cause fix alone.
            self._grid_cache[cur] = wk
            self._terrain_cache[cur] = set(getattr(state_reader, 'terrain_blocks', ()))
            self._comp_cache[cur] = connected_components(wk)
        walkable = self._grid_cache[cur]

        region = self._region(cur, px, py)
        node = (cur[0], cur[1], region)
        # The map we were standing on at the last resolved node, captured
        # BEFORE _cur_node is advanced below - this is what lets _choose_goals
        # recognise "the door directly behind me" (see _arrived_from's use
        # there). Deliberately taken from _cur_node rather than _prev: the
        # mid-transition guard above rewrites _prev with the CURRENT map while
        # waiting, which would erase exactly this information.
        prev_node = self._cur_node
        if prev_node is not None and prev_node[:2] != cur:
            self._arrived_from = prev_node
            self._arrived_at = (px, py)
        # Right after crossing an exit the arrival tile can be off the walkable
        # grid for a frame or two (mid-transition), giving region=None. Do NOT
        # learn or persist a degenerate (map, None) node - an earlier attempt
        # at this let that happen and it corrupted the whole graph with
        # dead-end nodes. Defer everything node-related until the region
        # resolves; _pending simply stays set an extra step in that case.
        if region is not None:
            if self._pending is not None:
                # Resolve the pending crossing ONLY if we actually left its
                # source node - if we are still standing in it (the crossing
                # press did not register as a transition, e.g. a blocked
                # attempt or interrupted by a battle), abandon it rather than
                # attribute a destination that may arrive many steps later
                # from an unrelated transition. This narrow, single-press
                # pending window is what makes the learning reliable.
                if node != self._pending[0]:
                    self._exit_dest[self._pending] = node
                    self._adj.setdefault(self._pending[0], {})[node] = self._pending[1]
                self._pending = None
            elif (self._cur_node is not None and node != self._cur_node
                  and self._prev is not None):
                # INCIDENTAL crossing: the map changed without a deliberate
                # step-through press, so _pending was never set and the edge
                # would otherwise never be learned - leaving the exit forever
                # "untried" and, if it is also the nearest one, re-chosen every
                # single step (the live Route 2 <-> Viridian City ping-pong).
                #
                # Attribution is kept deliberately strict, because widening the
                # learning window is exactly what corrupted the graph in this
                # planner's first attempt: CONNECTIONS ONLY (warps need the
                # narrow pending window - they are entered by pressing into a
                # door, and multi-frame warp transitions are hard to attribute),
                # the pressed direction must equal the connection's own compass
                # direction, its RAM-declared destination must be the map we
                # actually landed on, and it must be the ONLY exit matching all
                # of that. A battle, a blocked step, or a sideways walk can
                # therefore never be mistaken for a crossing.
                pmap, _pxy, paction, _pstep = self._prev
                if pmap != cur and paction in DIRS:
                    src = self._cur_node
                    step = DIRS[paction]
                    matches = [
                        eid for eid in self._node_exits.get(src, ())
                        if eid[0] == "C"
                        and Addresses.CONNECTION_DIR.get(eid[1]) == step
                        and self._exit_dmap.get((src, eid)) == cur
                    ]
                    if len(matches) == 1:
                        self._exit_dest[(src, matches[0])] = node
                        self._adj.setdefault(src, {})[node] = matches[0]
            self._nodes_seen.add(node)
            if node != self._cur_node:
                self._exploration_visits[node] = self._exploration_visits.get(node, 0) + 1
            self._cur_node = node

        region_tiles = ({t for t, c in self._comp_cache[cur].items() if c == region}
                        if region is not None else set())
        exits = self._reachable_exits(region_tiles, walkable, warps, conns,
                                      self._bounds_cache.get(cur))
        if region is not None:
            self._node_exits[node] = {e[0] for e in exits}
            # Remember each exit's RAM-DECLARED destination map (not the
            # learned destination NODE) so a crossing can still be attributed
            # after the fact from the map we land on - see act's incidental-
            # crossing learning.
            for eid, _tiles, dmap in exits:
                self._exit_dmap[(node, eid)] = dmap
        warp_tiles = {(wx, wy) for _, _, wx, wy in warps}
        blocked_here = {(x, y, a) for (b, n, x, y, a) in self._blocked
                        if (b, n) == cur}
        blocked_here |= self._terrain_cache.get(cur, set())

        # LIVE NPC TILES. The collision grid describes TERRAIN only, so a
        # person standing in a corridor is invisible to BFS - it routes
        # straight through them, the press never moves the player, and the
        # only recovery is `_blocked` learning it reactively after two failed
        # presses per direction.
        #
        # Measured on MT MOON B 2F (11,21), 2026-09-07: an NPC at (12,21),
        # directly right. `bfs_first_step` ignoring NPCs answered "right" -
        # into the person - every step for the whole budget, while the SAME
        # BFS with NPC tiles removed answered "down", a real route to the
        # target. The path was never blocked; only the planner's picture of
        # it was.
        #
        # Subtracted HERE at the point of use, never folded into
        # `_grid_cache`: NPCs wander, and a cached grid is kept for the whole
        # run, so poisoning it would invent permanent walls out of people who
        # walked away. Region membership deliberately keeps using the
        # unmodified grid too - which component a tile belongs to is a fact
        # about the map and must not flicker as someone strolls past.
        #
        # A goal tile is never subtracted: talking to somebody (the Pokemon
        # Center nurse, and later a gym leader) means walking INTO them on
        # purpose, and removing that tile would make the one thing we want
        # unreachable.
        try:
            npc_tiles = {(x, y) for _slot, x, y in state_reader.read_object_events()}
        except Exception:
            npc_tiles = set()   # reader unavailable: behave exactly as before
        interaction_walkable = walkable - (npc_tiles & self._exhausted_interactions)

        action, step_through = None, False
        interaction_route = False
        if region is not None:
            tile_target = getattr(self, '_tile_target', None)
            # Exact destinations use the same collision, NPC and blocked-edge
            # handling as map navigation. Callers decide when to interact.
            local_target = tile_target is not None and self._explicit_target in (None, cur)
            if local_target:
                if (px, py) == tile_target:
                    self._prev = None
                    return None
                choices = [(None, {tile_target})]
            else:
                choices = self._choose_goals(node, exits, walkable, region_tiles, (px, py))
            obstructed_exit = None
            for exit_id, goals in choices:
                if exit_id is None and not local_target and obstructed_exit is not None:
                    # Exhaust reachable exits before speaking to a blocker,
                    # but do not wander the tile frontier forever when a real
                    # exit is behind a story interaction (Mt. Moon fossils).
                    _, blocked_goals = obstructed_exit
                    a = interaction_first_step(interaction_walkable - (warp_tiles - blocked_goals),
                                               (px, py), blocked_goals, npc_tiles, blocked_here)
                    if a is not None:
                        action, interaction_route = a, True
                        break
                nav = walkable - (warp_tiles - goals) - (npc_tiles - goals if local_target else npc_tiles)
                a = self._path_step((node, exit_id), nav, (px, py), goals, blocked_here)
                if (a is None and exit_id is not None and (px, py) not in goals
                        and self._explicit_target is not None
                        and self._exit_dmap.get((node, exit_id)) == self._explicit_target):
                    # A camera-culled NPC can appear halfway to a known door.
                    # Try approaching its interaction before an unrelated exit;
                    # otherwise leaving its view repeatedly makes the same
                    # blocked door look reachable again (Route 25 -> Bill).
                    a = interaction_first_step(interaction_walkable - (warp_tiles - goals),
                                               (px, py), goals, npc_tiles, blocked_here)
                    interaction_route = a is not None
                if a is None and exit_id is not None and (px, py) not in goals:
                    if obstructed_exit is None:
                        obstructed_exit = (exit_id, goals)
                if a is None and local_target and (px, py) not in goals:
                    # An explicit approach may require speaking to a person
                    # blocking a corridor. Only use that route when avoidance
                    # cannot reach the requested tile.
                    a = interaction_first_step(interaction_walkable - (warp_tiles - goals),
                                               (px, py), goals, npc_tiles, blocked_here)
                if a is not None:
                    action = a
                    break
                # Arrived on a goal tile: cross it. This is the ONLY place
                # _pending is set - a single press, not the whole approach.
                if (px, py) in goals:
                    d = self._exit_step_dir(exit_id, px, py, walkable, blocked_here)
                    if d is not None:
                        action, step_through = d, True
                        if exit_id is not None:
                            self._pending = (node, exit_id)
                        break
                    elif exit_id is not None and (node, exit_id) not in self._exit_dest:
                        # _exit_step_dir gave up: every viable crossing press
                        # for this exit is already proven blocked (warp: all
                        # 4 directions; connection: its one direction). Not
                        # marking this "tried" left it winning "prefer
                        # untried" priority forever from OTHER tiles too -
                        # live-confirmed: the planner oscillated between this
                        # tile and a neighbor, repeatedly re-approaching a
                        # dead exit instead of moving on. Record it as tried
                        # with a self-loop destination (harmless - graph_digest
                        # already skips same-map destinations as
                        # uninformative) so _has_untried/_choose_goals treat
                        # it the same as any other exhausted exit.
                        self._exit_dest[(node, exit_id)] = node

        # Last resort: nothing reachable (region unresolved, or boxed in).
        # Take any not-known-blocked step onto walkable ground (not a door),
        # preferring an unvisited tile, so the planner keeps moving and
        # marking blocks instead of freezing.
        if action is None:
            opts = []
            for name, (dx, dy) in DIRS.items():
                if (px, py, name) in blocked_here:
                    continue
                nb = (px + dx, py + dy)
                # npc_tiles excluded for the same reason as above: stepping
                # into a person does not move the player, so offering it as
                # the "keep moving" option is exactly the wasted press this
                # fallback exists to avoid.
                if nb in walkable and nb not in warp_tiles and nb not in npc_tiles:
                    unvisited = (cur[0], cur[1], nb[0], nb[1]) not in self._visited
                    opts.append((0 if unvisited else 1, name))
            if opts:
                opts.sort()
                action = opts[0][1]

            # BOXED IN BY OUR OWN GIVE-UPS. Every direction is now a wall or a
            # _blocked entry, so even the last resort has nothing and act()
            # would return None - forever, since nothing else moves the player
            # and therefore nothing ever changes.
            #
            # Measured 2026-09-03 on MT MOON B 2F (36,6): down and right are
            # real walls, up and left are walkable non-warp tiles that were
            # both learned blocked (34 blocked entries on that map). The agent
            # sat there for 350+ steps with in_battle False and an empty enemy
            # party. _navigate_step's only recovery is _clear_stuck_dialog,
            # which presses A to clear DIALOGUE and cannot help a planner that
            # has no move.
            #
            # _blocked is a heuristic: an entry lands after two consecutive
            # failed presses, which a transient (an NPC in the way, a battle
            # interrupting, the ~16-frame position lag) produces routinely.
            # That is why persisting it across runs was removed in 3b122ec -
            # but WITHIN a run it still only ever grows. If those guesses have
            # boxed us in completely, at least one of them is wrong, so drop
            # this map's entries and let them be re-learned. Strictly better
            # than freezing: the worst case is re-walking a genuinely blocked
            # edge once and re-marking it.
            #
            # Clears the whole MAP's entries, not just this tile's. Clearing
            # only the tile was tried and measured WORSE (4 seeds, 2000 steps):
            # 7/9/9/9 vs 9/9/9/9, with MORE box-ins (114 vs 103) and 57
            # forced-switch firings on the seed that regressed - stepping out
            # of a one-tile clear just re-blocks and comes straight back.
            #
            # KNOWN LIMITATION, do not read this as healthy: ~100 box-ins per
            # 2000-step run is not a rare recovery, it means _blocked is
            # accumulating very fast in Mt. Moon. Leading suspect, UNTESTED: a
            # move press interrupted by a wild encounter does not move the
            # player, two of those in a row mark the edge blocked, and Mt.
            # Moon's encounter rate makes that constant. This unfreezes the
            # planner; it does not fix whatever generates the entries.
            learned_here = {(x, y, a) for b, n, x, y, a in self._blocked if (b, n) == cur}
            if action is None and learned_here:
                print(f"  [UNBLOCK] boxed in at {(px, py)} on "
                      f"{MAP_NAMES.get(cur, cur)} - clearing "
                      f"{len(learned_here)} learned-blocked moves for this map")
                self._blocked = {b for b in self._blocked if (b[0], b[1]) != cur}
                for name, (dx, dy) in DIRS.items():
                    nb = (px + dx, py + dy)
                    if (nb in walkable and nb not in warp_tiles and nb not in npc_tiles
                            and (px, py, name) not in self._terrain_cache.get(cur, set())):
                        action = name
                        break

        if (getattr(self, '_tile_target', None) is not None or interaction_route) and action in DIRS:
            dx, dy = DIRS[action]
            if (px + dx, py + dy) in npc_tiles:
                facing = getattr(state_reader, 'read_player_facing', lambda: None)()
                if facing == action:
                    self._interaction_pending = ((px + dx, py + dy), False)
                    action = 'a'

        self._prev_xy = (px, py)
        self._prev = (cur, (px, py), action, step_through)
        return action
