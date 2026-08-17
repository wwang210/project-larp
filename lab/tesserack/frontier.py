"""Frontier-based exploration planner (the poke.AI idea) over the RAM collision
grid.

Unlike the RL policy - which optimises a local-novelty reward and, measured
across seeds, does not out-navigate random weights - this PLANS. Each step it
reads the whole current-map walkability grid from VMap and BFS-paths toward a
goal, then takes the first step of that path. The goal, in priority order:

  1. GOAL-DIRECTED: if the accumulated map graph knows a route to the next
     forward progression map, head to the first hop's warp tile / border.
  2. EXPLORE GATES: else head to the nearest warp tile leading to a map not yet
     seen - warps are where map progress happens, so this discovers new maps
     (and their warps, growing the graph) far faster than tile wandering.
  3. EXPLORE TILES: else head to the nearest tile frontier (a walkable tile
     adjacent to somewhere not yet stepped on) to uncover more of this map.

The map graph fills in as maps are entered, so a multi-hop gate (Route 2 -> gate
building -> Viridian Forest) chains automatically: entering the gate reveals its
warp to the forest, which then satisfies rule 1.

Navigation without hoping the policy learns it from reward. The whole map grid,
the warp table, and the connection table all come straight from RAM (see
StateReader.read_walkable_grid / read_warps / read_connections), so no vision or
SLAM is needed - the advantage of a RAM-based agent over a pixel-based one.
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


class FrontierPlanner:
    """Stateful planner: accumulates the map-connectivity graph and per-map
    walkability, and picks an action each step. One per run (like a Harness)."""

    def __init__(self):
        self._name_to_map = {name: bn for bn, name in MAP_NAMES.items()}
        self._graph = {}                 # map -> {neighbour_map: (kind, info)}
        self._grid_cache = {}            # map -> frozenset of walkable (x, y)
        self._visited = set()            # (bank, num, x, y) stepped on
        self._maps_seen = set()          # (bank, num) entered
        self._prev_xy = None             # last tile seen
        self._last_dir = None            # last actual move dir, to walk through a door
        self._blocked = set()            # (bank,num,x,y,action) moves that failed
        self._prev = None                # (map, xy, action, was_stepthrough) last step
        self._stall_key = None           # (map,x,y,action) currently stalling on
        self._stall_count = 0            # consecutive no-move presses of it
        self._explicit_target = None     # (bank, num) override, e.g. an LLM navigate task

    def set_target(self, bank: int, num: int):
        """Override the checkpoint-derived forward target with an explicit
        destination map - e.g. an LLM-issued `navigate` task names a place, not
        "whatever's forward on the checkpoint ladder". Persists across steps
        until the map is reached or a new target is set; `act()` clears it once
        that map is entered, so the planner reverts to forward-checkpoint
        exploration afterward unless the caller sets a new one."""
        self._explicit_target = (bank, num)

    def clear_target(self):
        self._explicit_target = None

    def _forward_target(self):
        """(bank, num) of the current goal: an explicit override if set, else
        the next progression map after the furthest reached - the same
        forward-aware rule the goal-bearing uses."""
        if self._explicit_target is not None:
            return self._explicit_target
        map_cps = [(i, self._name_to_map.get(cp["map_visited"]))
                   for i, cp in enumerate(CHECKPOINTS) if cp.get("map_visited")]
        frontier = -1
        for i, bn in map_cps:
            if bn is not None and bn in self._maps_seen:
                frontier = i
        for i, bn in map_cps:
            if i > frontier and bn is not None and bn not in self._maps_seen:
                return bn
        return None

    def _first_hop(self, cur, target):
        """BFS the map graph for the route cur -> target; return (child_map,
        (kind, info)) for the first hop, or None if no route is known yet."""
        if target is None or cur == target:
            return None
        prev = {cur: None}
        q = deque([cur])
        while q:
            nd = q.popleft()
            if nd == target:
                break
            for nb, hop in self._graph.get(nd, {}).items():
                if nb not in prev:
                    prev[nb] = (nd, hop)
                    q.append(nb)
        if target not in prev:
            return None
        nd, child, hop = target, None, None
        while prev[nd] is not None:
            parent, h = prev[nd]
            child, hop = nd, h
            nd = parent
        return child, hop

    def _goal_candidates(self, cur, walkable, warps, px, py):
        """Goal-tile sets to try this step, best first (see the module
        docstring). Returned as a LIST so the caller can fall to the next when a
        route is fully blocked, rather than freezing."""
        cands = []

        # 1. goal-directed, but only trust it for a FORWARD hop. A route to an
        #    unseen target necessarily ends by entering it, so the useful case is
        #    when the first hop IS the target (we border it) or leads to a map we
        #    have not seen. If the first hop backtracks into an already-seen map,
        #    the graph is routing us the wrong way - a single map node hides
        #    internal splits (Route 2 is one node but the forest cuts it in two,
        #    so "forest -> gate -> Route 2 -> Pewter" is a graph path no tile path
        #    can follow). Fall through to exploration instead.
        hop = self._first_hop(cur, self._forward_target())
        if hop is not None:
            child, (kind, info) = hop
            if child == self._forward_target() or child not in self._maps_seen:
                if kind == "warp":
                    t = {(wx, wy) for b, n, wx, wy in warps
                         if (b, n) == child and (wx, wy) in walkable}
                else:
                    t = self._edge_tiles(walkable,
                                         Addresses.CONNECTION_DIR.get(info))
                if t:
                    cands.append(t)

        # 2. explore gates: warp tiles to maps not yet seen.
        gate = {(wx, wy) for b, n, wx, wy in warps
                if (b, n) not in self._maps_seen and (wx, wy) in walkable}
        if gate:
            cands.append(gate)

        # 3. explore tiles: the tile frontier of this map.
        here = {(x, y) for (b, n, x, y) in self._visited if (b, n) == cur}
        front = tile_frontier(walkable, here)
        if front:
            cands.append(front)
        return cands

    @staticmethod
    def _edge_tiles(walkable, d):
        if not walkable or not d:
            return set()
        dx, dy = d
        if dx > 0:
            m = max(x for x, y in walkable); return {(x, y) for x, y in walkable if x == m}
        if dx < 0:
            m = min(x for x, y in walkable); return {(x, y) for x, y in walkable if x == m}
        if dy > 0:
            m = max(y for x, y in walkable); return {(x, y) for x, y in walkable if y == m}
        m = min(y for x, y in walkable); return {(x, y) for x, y in walkable if y == m}

    def act(self, state, state_reader):
        """Choose an action name (or None) for the current state."""
        cur = (state.map_bank, state.map_num)
        px, py = state.player_x, state.player_y
        self._maps_seen.add(cur)
        self._visited.add((cur[0], cur[1], px, py))
        # An explicit target is reached once we stand on its map; clear it so a
        # stale target doesn't linger and pull the planner back after the
        # caller moves on to a different task (checkpoint-forward exploration
        # resumes automatically since _forward_target falls through when unset).
        if self._explicit_target is not None and cur == self._explicit_target:
            self._explicit_target = None
        # Remember the last direction we actually moved, so we can keep walking
        # into a doorway even on the second press where the tile does not change.
        if self._prev_xy is not None and self._prev_xy != (px, py):
            self._last_dir = ((px > self._prev_xy[0]) - (px < self._prev_xy[0]),
                              (py > self._prev_xy[1]) - (py < self._prev_xy[1]))
        # Learn a blocked transition from failed moves. A single no-move is not
        # enough: pressing a NEW direction in Gen 3 only turns the character
        # (no step), so the first press routinely does not move even on open
        # ground. Require TWO consecutive no-move presses of the same edge before
        # calling it blocked - by the second press we are already facing that way,
        # so a still-failed move is a real wall/ledge/object, not a turn.
        if self._prev is not None:
            pmap, pxy, paction, pstep = self._prev
            if paction in DIRS and pmap == cur and not pstep:
                if pxy == (px, py):                       # did not move
                    key = (cur, px, py, paction)
                    if key == self._stall_key:
                        self._stall_count += 1
                    else:
                        self._stall_key, self._stall_count = key, 1
                    if self._stall_count >= 2:
                        self._blocked.add((cur[0], cur[1], px, py, paction))
                else:
                    self._stall_key, self._stall_count = None, 0

        if cur not in self._grid_cache:
            g = state_reader.read_walkable_grid()
            self._grid_cache[cur] = frozenset(g[0]) if g else frozenset()
        walkable = self._grid_cache[cur]

        warps = state_reader.read_warps()
        node = self._graph.setdefault(cur, {})
        for d, b, n in state_reader.read_connections():
            node[(b, n)] = ("conn", d)
        for b, n, wx, wy in warps:
            node.setdefault((b, n), ("warp", None))

        warp_tiles = {(wx, wy) for _, _, wx, wy in warps}
        blocked_here = {(x, y, a) for (b, n, x, y, a) in self._blocked
                        if (b, n) == cur}

        action, step_through = None, False
        for goals in self._goal_candidates(cur, walkable, warps, px, py):
            # Path over walkable ground, but treat non-goal warp tiles as walls
            # so a route never steps through an unwanted door en route elsewhere.
            nav = walkable - (warp_tiles - goals)
            action = bfs_first_step(nav, (px, py), goals, blocked_here)
            if action is not None:
                break
            # Step THROUGH a goal warp we have arrived on. A warp does not
            # teleport until you press INTO the door, and the door leads off the
            # walkable map (a building edge / map boundary), so press toward a
            # neighbour that is not walkable. Repeating the approach direction is
            # wrong when we arrived along a ROW of warp tiles (e.g. the forest
            # south gate spans 3 tiles): walking sideways across them never
            # triggers the warp - you must step down into the gate.
            if (px, py) in goals and (px, py) in warp_tiles:
                door = None
                for name, (dx, dy) in DIRS.items():
                    if (px + dx, py + dy) not in walkable:
                        door = name
                        if self._last_dir == (dx, dy):
                            break            # prefer the door we're facing
                if door is None and self._last_dir:
                    for name, step in DIRS.items():
                        if step == self._last_dir:
                            door = name
                            break
                if door is not None:
                    action, step_through = door, True
                    break

        # Last resort: no goal is reachable (boxed in by one-way ledges the
        # collision grid does not model, or a fully-explored pocket). Take any
        # not-known-blocked step onto walkable ground, preferring a tile not yet
        # stood on, so the planner keeps moving and marking blocks instead of
        # freezing. It may not escape a true ledge trap, but it never hangs.
        if action is None:
            opts = []
            for name, (dx, dy) in DIRS.items():
                if (px, py, name) in blocked_here:
                    continue
                nb = (px + dx, py + dy)
                if nb in walkable and nb not in warp_tiles:   # don't wander into a door
                    unvisited = (cur[0], cur[1], nb[0], nb[1]) not in self._visited
                    opts.append((0 if unvisited else 1, name))
            if opts:
                opts.sort()
                action = opts[0][1]

        self._prev_xy = (px, py)
        self._prev = (cur, (px, py), action, step_through)
        return action
