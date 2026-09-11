"""Event-gated story interactions using ordinary movement and button inputs.

Coordinates/flags: pret/pokefirered Route25_SeaCottage map and scripts.
No game flags, inventory or coordinates are written to RAM.
"""


def interact_at(harness, state, stand, facing):
    if (state.player_x, state.player_y) != stand:
        return harness._navigate_step(state, (state.map_bank, state.map_num, *stand))
    if harness.state_reader.read_player_facing() != facing:
        harness.emulator.press(facing, hold_frames=4, release_frames=4)
    else:
        harness.emulator.press('a', hold_frames=8, release_frames=24)
    return harness.state_reader.read()


def help_bill_step(harness, state):
    if state.in_battle:
        return harness._navigate_step(state, (30, 0))
    here = (state.map_bank, state.map_num)
    if here != (30, 0):
        from . import battle
        strongest = max(enumerate(state.party), key=lambda item: item[1].level) if state.party else None
        if strongest and (strongest[1].current_hp * 10 <= strongest[1].max_hp * 7
                          or strongest[1].status or any(p.current_hp == 0 for p in state.party)):
            harness._bill_heal_pending = True
        if getattr(harness, '_bill_heal_pending', False):
            if here == (7, 3) and not battle.needs_healing(state.party):
                harness._bill_heal_pending = False
                if strongest and strongest[0]:
                    harness.emulator.set_party_lead(strongest[0], lambda: [p.species_id for p in harness.state_reader.read().party])
                    return harness.state_reader.read()
            else:
                back = {(3, 44): (3, 43), (3, 43): (3, 3)}
                target = back.get(here, (7, 3, *harness.emulator.NURSE_STAND_TILE))
                if here[0] == 7 and here != (7, 3):
                    target = (3, 3)
                return harness._navigate_step(state, target)
        route = {(3, 3): (3, 43), (3, 43): (3, 44), (3, 44): (30, 0)}
        return harness._navigate_step(state, (3, 3) if here[0] == 7 else route.get(here, (3, 3)))
    positions = {(x, y) for _, x, y in harness.state_reader.read_object_events()}
    if state.story_flags.get('helped_bill'):
        # Bill emerges at (7,5); animation can take several seconds.
        return interact_at(harness, state, (7, 6), 'up')
    if (10, 6) in positions:
        return interact_at(harness, state, (10, 7), 'up')
    # Bill entered the teleporter: operate the PC from its south side.
    return interact_at(harness, state, (4, 6), 'up')


def fossil_step(harness, state):
    """Accept the fossil prompt; generic B-to-close recovery declines it."""
    return interact_at(harness, state, (13, 8), 'up')


def needs_fossil_interaction(harness, state):
    if ((state.map_bank, state.map_num) != (1, 3)
            or state.story_flags.get('mt_moon_fossil') is not False):
        harness._fossil_pending = False
    elif state.player_x <= 15 and state.player_y <= 14:
        harness._fossil_pending = True
    # An approach can temporarily detour outside the activation area.
    # Keep its destination until the event completes or the map changes.
    return getattr(harness, '_fossil_pending', False)


def captain_step(harness, state):
    here = (state.map_bank, state.map_num)
    if here == (3, 5):
        if (state.player_x, state.player_y) == (23, 34):
            harness.emulator.press('down', hold_frames=16, release_frames=12)
            return harness.state_reader.read()
        return harness._navigate_step(state, (3, 5, 23, 34))
    if here[0] == 9:
        return harness._navigate_step(state, (3, 5))
    ship_route = {(1, 4): (1, 5), (1, 5): (1, 6), (1, 6): (1, 11)}
    if here in ship_route:
        return harness._navigate_step(state, ship_route[here])
    if state.in_battle or (state.map_bank, state.map_num) != (1, 11):
        return harness._navigate_step(state, (1, 11))
    return interact_at(harness, state, (5, 5), 'up')


def rocket_step(harness, state):
    if state.in_battle:
        return harness._navigate_step(state, (3, 3, 33, 6))
    if (state.map_bank, state.map_num) == (7, 1):
        return harness._navigate_step(state, (7, 1, 4, 1))
    if (state.map_bank, state.map_num) == (3, 3) and state.player_x >= 30 and state.player_y <= 9:
        return interact_at(harness, state, (32, 6), 'right')
    return harness._navigate_step(state, (7, 1))


def nurse_step(harness, state):
    center = (9, 1) if 'VERMILION CITY' in harness._visited_maps else (7, 3)
    return harness._navigate_step(state, (*center, *harness.emulator.NURSE_STAND_TILE))


def vermilion_gym_step(harness, state):
    if state.map_name.startswith('SSANNE'):
        return vermilion_step(harness, state)
    if (state.map_bank, state.map_num) == (3, 5):
        if state.player_x <= 19 and state.player_y >= 24:
            return harness._navigate_step(state, (9, 6))
        if (not state.story_flags.get('vermilion_tree_cut')
                and abs(state.player_x - 19) + abs(state.player_y - 24) > 6):
            # Object events are camera-culled. Approach the entrance before
            # interpreting an absent tree as having already been cut.
            return harness._navigate_step(state, (3, 5, 19, 23))
        objects = {(x, y) for _, x, y in harness.state_reader.read_object_events()}
        if (19, 24) in objects:
            return interact_at(harness, state, (19, 23), 'down')
    return harness._navigate_step(state, (9, 6))


def surge_counter(state):
    from . import battle
    def effective(mon):
        return any(mid in battle.MOVE_DATA and battle.MOVE_DATA[mid][1] > 0
                   and battle.type_effectiveness(battle.MOVE_DATA[mid][0], ('electric',)) > 1
                   for mid, _ in mon.moves)
    if not state.party:
        return None
    slot, mon = max(enumerate(state.party), key=lambda item: (effective(item[1]), item[1].level))
    return slot, mon, max(battle.GYM_LEADER_TEAM_LEVELS['Lt. Surge']) + (2 if effective(mon) else 4)


def surge_step(harness, state):
    """Prepare, solve the switches through observed outcomes, then approach Surge."""
    from . import battle
    if state.badges & 4:
        return state
    in_gym = (state.map_bank, state.map_num) == (9, 6)
    if state.in_battle:
        if in_gym:
            harness._surge_in_attempt = True
        return harness._navigate_step(state, (9, 6))
    if getattr(harness, '_surge_in_attempt', False):
        outcome = harness.emulator.read_memory(0x02023E8A)
        if outcome in (1, 2):
            harness._surge_in_attempt = False
            if outcome == 2:
                harness._surge_losses = getattr(harness, '_surge_losses', 0) + 1
    if getattr(harness, '_surge_losses', 0):
        harness._fail_misty_preparation('A Vermilion gym loss requires a revised strategy before retrying')
        return state
    plan = surge_counter(state)
    if plan is None:
        harness._fail_misty_preparation('No party available for Lt. Surge')
        return state
    slot, counter, target = plan
    training = counter.level < target
    harness._counter_training = training
    if training and not harness.config.train_when_underleveled:
        harness._fail_misty_preparation(f'{counter.species_name} needs level {target}; training is disabled')
        return state
    attacks = [(mid, pp) for mid, pp in counter.moves if mid in battle.MOVE_DATA
               and battle.MOVE_DATA[mid][1] > 0
               and battle.type_effectiveness(battle.MOVE_DATA[mid][0], ('electric',)) >= 1]
    if not attacks:
        harness._fail_misty_preparation('Lt. Surge candidate lacks a neutral or effective damaging move')
        return state
    if (counter.current_hp * 10 <= counter.max_hp * 7 or counter.status
            or not any(pp > 0 for _, pp in attacks)
            or (not in_gym and not training and battle.needs_healing(state.party))):
        harness._counter_heal_pending = True
    if getattr(harness, '_counter_heal_pending', False):
        if (state.map_bank, state.map_num) == (9, 1) and not battle.needs_healing(state.party):
            harness._counter_heal_pending = False
        else:
            if in_gym:
                return harness._navigate_step(state, (3, 5))
            if ((state.map_bank, state.map_num) == (3, 5)
                    and state.player_y >= 24 and state.player_x < 20
                    and not state.story_flags.get('vermilion_tree_cut')):
                return interact_at(harness, state, (19, 25), 'up')
            return harness._navigate_step(state, (9, 1, *harness.emulator.NURSE_STAND_TILE))
    if slot:
        harness.emulator.set_party_lead(slot, lambda: [p.species_id for p in harness.state_reader.read().party])
        return harness.state_reader.read()
    if training:
        if (state.map_bank, state.map_num) != (3, 24):
            return harness._navigate_step(state, (3, 24))
        from .frontier import bfs_distance
        grid = harness.state_reader.read_walkable_grid()[0]
        xy = (state.player_x, state.player_y)
        candidates = [(bfs_distance(grid, xy, {tile}, harness.state_reader.terrain_blocks), tile)
                      for tile in harness.state_reader.encounter_tiles if tile != xy]
        reachable = [(distance, tile) for distance, tile in candidates if distance is not None]
        if reachable:
            return harness._navigate_step(state, (3, 24, *min(reachable)[1]))
        harness._fail_misty_preparation('No reachable Route 6 training grass')
        return state
    if not in_gym:
        return vermilion_gym_step(harness, state)
    if state.story_flags.get('surge_switches'):
        if not getattr(harness, '_surge_open_geometry', False):
            if harness._nav_planner is not None:
                harness._nav_planner.invalidate_geometry(9, 6)
            harness._surge_open_geometry = True
        return interact_at(harness, state, (5, 3), 'up')
    return surge_switch_step(harness, state)


def surge_switch_step(harness, state):
    # Three rows of five cans. Search them; do not read the hidden switch IDs.
    cans = [(1 + 2 * col, 10 + 2 * row) for row in range(3) for col in range(5)]
    pending = getattr(harness, '_surge_can_pending', None)
    if pending is not None:
        if harness.emulator.field_controls_locked():
            harness.emulator.press('b', 8, 24)
            return harness.state_reader.read()
        before_first = harness._surge_can_before_first
        now_first = state.story_flags.get('surge_first_switch', False)
        if now_first and not before_first:
            x, y = cans[pending]
            harness._surge_can_queue = [i for i, (cx, cy) in enumerate(cans)
                                        if abs(cx-x) + abs(cy-y) == 2]
        elif before_first and not now_first:
            harness._surge_can_queue = list(range(15))
        harness._surge_can_pending = None
        return state
    queue = getattr(harness, '_surge_can_queue', None)
    if not queue:
        queue = list(range(15))
        harness._surge_can_queue = queue
    index = queue[0]
    x, y = cans[index]
    stand = (x, y + 1)
    if (state.player_x, state.player_y) != stand or harness.state_reader.read_player_facing() != 'up':
        return interact_at(harness, state, stand, 'up')
    queue.pop(0)
    harness._surge_can_pending = index
    harness._surge_can_before_first = state.story_flags.get('surge_first_switch', False)
    harness.emulator.press('a', 8, 24)
    return harness.state_reader.read()


def vermilion_step(harness, state):
    """The pre-Cut/Tea route uses the robbed house and Underground Path."""
    here = (state.map_bank, state.map_num)
    ship_exit = {(1, 11): (1, 6), (1, 6): (1, 5), (1, 5): (1, 4),
                 (1, 4): (3, 5)}
    if here in ship_exit:
        # Use each adjacent map, including the stair out of the captain's
        # office, rather than exploring cabin objects for a distant target.
        return harness._navigate_step(state, ship_exit[here])
    if here == (7, 1):
        return harness._navigate_step(state, (7, 1, 4, 1))
    if here == (3, 3):
        if state.player_x >= 31 and state.player_y <= 10:
            harness._cerulean_back_exit = True
        if not getattr(harness, '_cerulean_back_exit', False):
            target = (7, 1)
        elif state.player_y < 33:
            # The central south opening is a Cut tree. The eastern corridor
            # reached through the robbed house goes around that obstruction.
            target = (3, 3, 39, 33)
        else:
            target = (3, 23)
    elif here == (3, 23):
        target = (1, 30)
    elif here == (1, 30):
        target = (1, 31)
    elif here == (1, 31):
        target = (1, 32)
    elif here == (1, 32):
        target = (3, 24)
    elif here == (3, 24):
        target = (3, 5)
    elif here in ((3, 43), (3, 44), (30, 0)) or here[0] == 7:
        target = (3, 3)
    else:
        target = (3, 5)
    return harness._navigate_step(state, target)
