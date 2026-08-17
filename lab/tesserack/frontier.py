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
needed) IS the forward target; an untried exit to a brand-new map; any other
untried exit (to learn it); a LEARNED route whose first hop leads toward a node
in the target map; a route back to a node that still has untried exits
(systematic exploration); the current region's own tile frontier; and only as a
last resort, an exit already known to lead somewhere already seen.

The whole map grid, the warp table, and the connection table come straight from
RAM (StateReader.read_walkable_grid / read_warps / read_connections), so no
vision or SLAM is needed - the advantage of a RAM-based agent over a pixel one.
"""
from collections import deque

from .config import CHECKPOINTS
from .state import MAP_NAMES, Addresses

# Action name -> (dx, dy) in map coordinates (y grows downward).
DIRS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def bfs_first_step(walkable, start, goals, blocked=None):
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
                while prev[node] is not None:
                    node, first = prev[node]
                return first
            q.append(nb)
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


def edge_tiles(full_walkable, region_tiles, d):
    """Tiles in `region_tiles` that sit on the TRUE boundary of the whole map in
    direction `d`, for a connection exit. Deliberately computed from the WHOLE
    map's walkable set, not the region's own local extreme: a region that is
    disconnected from the map's real edge (like Route 2's south half, which
    never reaches the northern border Viridian Forest sits behind) must not be
    offered a connection exit it cannot actually reach - taking the region's own
    min/max would wrongly treat its local edge as if it were the map boundary.
    """
    if not full_walkable or not region_tiles or not d:
        return set()
    dx, dy = d
    if dx > 0:
        m = max(x for x, y in full_walkable)
        return {(x, y) for x, y in region_tiles if x == m}
    if dx < 0:
        m = min(x for x, y in full_walkable)
        return {(x, y) for x, y in region_tiles if x == m}
    if dy > 0:
        m = max(y for x, y in full_walkable)
        return {(x, y) for x, y in region_tiles if y == m}
    m = min(y for x, y in full_walkable)
    return {(x, y) for x, y in region_tiles if y == m}


class FrontierPlanner:
    """Stateful planner: accumulates a (map, region) exit graph and per-map
    walkability, and picks an action each step. One per run (like a Harness)."""

    def __init__(self):
        self._name_to_map = {name: bn for bn, name in MAP_NAMES.items()}
        self._grid_cache = {}            # map -> frozenset of walkable (x, y)
        self._comp_cache = {}            # map -> {tile: region_id}
        self._visited = set()            # (bank, num, x, y) stepped on
        self._nodes_seen = set()         # (bank, num, region) entered
        self._node_exits = {}            # node -> set of exit_ids seen there
        self._exit_dest = {}             # (node, exit_id) -> dest node  LEARNED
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
        self._explicit_target = None     # (bank, num) override, e.g. an LLM task

    def set_target(self, bank: int, num: int):
        """Override the checkpoint-derived forward target with an explicit
        destination map - e.g. an LLM-issued `navigate` task names a place, not
        "whatever's forward on the checkpoint ladder"."""
        self._explicit_target = (bank, num)

    def clear_target(self):
        self._explicit_target = None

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

    def _reachable_exits(self, region_tiles, walkable, warps, conns):
        """Exits leaving the CURRENT region: (exit_id, goal_tiles, dest_map). A
        warp exit is keyed by its DESTINATION map and its goal is every warp
        tile in this region that reaches it - a gate is often a row of
        interchangeable warp tiles, and committing to one specific tile can
        land on a corner that will not open. A connection exit is keyed by its
        compass direction and reached at the region's tiles on the map's TRUE
        boundary that way (see edge_tiles)."""
        exits = []
        warp_dests = {}
        for b, n, wx, wy in warps:
            if (wx, wy) in region_tiles:
                warp_dests.setdefault((b, n), set()).add((wx, wy))
        for dmap, tiles in warp_dests.items():
            exits.append((("W", dmap), tiles, dmap))
        for d, b, n in conns:
            edge = edge_tiles(walkable, region_tiles, Addresses.CONNECTION_DIR.get(d))
            if edge:
                exits.append((("C", d), edge, (b, n)))
        return exits

    def _has_untried(self, node):
        return any((node, eid) not in self._exit_dest
                   for eid in self._node_exits.get(node, ()))

    def _route_to_untried(self, node):
        """First-hop exit_id toward the nearest KNOWN node that still has an
        untried exit, over the LEARNED node graph - turns local exploration
        into systematic exploration: once a region's own exits are all tried,
        go back (re-taking tried exits) to somewhere new to try."""
        prev = {node: None}
        q = deque([node])
        found = None
        while q:
            nd = q.popleft()
            if nd != node and self._has_untried(nd):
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

    def _choose_goals(self, node, exits, walkable, region_tiles):
        """Ordered (exit_id | None, goal_tiles) candidates, best first (see the
        module docstring for the priority order)."""
        target = self._forward_target()
        by_id = {eid: tiles for eid, tiles, _ in exits}
        scored = []
        for eid, tiles, dmap in exits:
            tried = (node, eid) in self._exit_dest
            if dmap == target:
                pr = 0                              # direct hop to the goal
            elif not tried:
                pr = 1 if dmap not in self._seen_maps() else 2   # fresh ground
            else:
                pr = 7                              # tried, revisit only if desperate
            scored.append((pr, eid, tiles))

        multi = self._route_toward_target_map(node, target)
        if multi is not None and multi in by_id:
            scored.append((3, multi, by_id[multi]))

        route = self._route_to_untried(node)
        if route is not None and route in by_id:
            scored.append((4, route, by_id[route]))

        here = {(x, y) for (b, n, x, y) in self._visited if (b, n) == node[:2]}
        front = tile_frontier(walkable, here)
        if front:
            scored.append((5, None, front))

        scored.sort(key=lambda s: s[0])
        return [(eid, tiles) for _, eid, tiles in scored]

    def _exit_step_dir(self, exit_id, px, py, walkable):
        """The button that actually crosses an exit we have arrived on: for a
        connection, its compass direction (walk off the edge); for a warp, the
        door - a neighbour off the walkable map - since walking sideways across
        a row of warp tiles never triggers the warp."""
        if exit_id is not None and exit_id[0] == "C":
            d = Addresses.CONNECTION_DIR.get(exit_id[1])
            for name, step in DIRS.items():
                if step == d:
                    return name
            return None
        door = None
        for name, (dx, dy) in DIRS.items():
            if (px + dx, py + dy) not in walkable:
                door = name
                if self._last_dir == (dx, dy):
                    break                    # prefer the door we are facing
        if door is None and self._last_dir:
            for name, step in DIRS.items():
                if step == self._last_dir:
                    door = name
                    break
        return door

    # ---- main step ------------------------------------------------------
    def act(self, state, state_reader):
        cur = (state.map_bank, state.map_num)
        px, py = state.player_x, state.player_y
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
        if self._prev is not None:
            pmap, pxy, paction, pstep = self._prev
            if paction in DIRS and pmap == cur and not pstep:
                if pxy == (px, py):
                    key = (cur, px, py, paction)
                    if key == self._stall_key:
                        self._stall_count += 1
                    else:
                        self._stall_key, self._stall_count = key, 1
                    if self._stall_count >= 2:
                        self._blocked.add((cur[0], cur[1], px, py, paction))
                else:
                    self._stall_key, self._stall_count = None, 0

        warps = state_reader.read_warps()
        if cur not in self._grid_cache:
            g = state_reader.read_walkable_grid()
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
            self._grid_cache[cur] = wk
            self._comp_cache[cur] = connected_components(wk)
        walkable = self._grid_cache[cur]

        region = self._region(cur, px, py)
        node = (cur[0], cur[1], region)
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
            self._nodes_seen.add(node)
            self._cur_node = node

        conns = state_reader.read_connections()
        region_tiles = ({t for t, c in self._comp_cache[cur].items() if c == region}
                        if region is not None else set())
        exits = self._reachable_exits(region_tiles, walkable, warps, conns)
        if region is not None:
            self._node_exits[node] = {e[0] for e in exits}
        warp_tiles = {(wx, wy) for _, _, wx, wy in warps}
        blocked_here = {(x, y, a) for (b, n, x, y, a) in self._blocked
                        if (b, n) == cur}

        action, step_through = None, False
        if region is not None:
            for exit_id, goals in self._choose_goals(node, exits, walkable, region_tiles):
                nav = walkable - (warp_tiles - goals)
                a = bfs_first_step(nav, (px, py), goals, blocked_here)
                if a is not None:
                    action = a
                    break
                # Arrived on a goal tile: cross it. This is the ONLY place
                # _pending is set - a single press, not the whole approach.
                if (px, py) in goals:
                    d = self._exit_step_dir(exit_id, px, py, walkable)
                    if d is not None:
                        action, step_through = d, True
                        if exit_id is not None:
                            self._pending = (node, exit_id)
                        break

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
                if nb in walkable and nb not in warp_tiles:
                    unvisited = (cur[0], cur[1], nb[0], nb[1]) not in self._visited
                    opts.append((0 if unvisited else 1, name))
            if opts:
                opts.sort()
                action = opts[0][1]

        self._prev_xy = (px, py)
        self._prev = (cur, (px, py), action, step_through)
        return action
