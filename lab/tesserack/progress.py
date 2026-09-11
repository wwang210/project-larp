"""Read-only progress and step accounting. Never supplies planner decisions.

One step is a harness action, not an emulator frame or a unit of wall time.
Intervals belong to the state observed before the action. Unchanged position
is observable, but is not by itself evidence of wasted work (battles/dialogue).
"""
from collections import Counter
from . import battle


def misty_readiness(state, training_enabled, heal_pending=False, losses=0):
    types = set(battle.types_effective_against(battle.GYM_LEADER_TYPES['Misty']))
    candidates = [(i, p) for i, p in enumerate(state.party)
                  if types.intersection(battle.species_types(p.species_id))]
    candidates = candidates or list(enumerate(state.party))
    result = dict(leader='Misty', ready=False, training_enabled=training_enabled,
                  blockers=[], counter=None, gym_losses=losses)
    if not candidates:
        result['blockers'] = ['no_party']
        return result
    slot, mon = max(candidates, key=lambda ip: ip[1].level)
    target = max(battle.GYM_LEADER_TEAM_LEVELS['Misty']) + 2
    if mon.species_id == 25:
        target = max(target, 26)
    training = training_enabled and mon.level < target
    move = battle.has_water_counter_move(mon)
    move_pp = battle.has_water_counter_move(mon, require_pp=True)
    healing = bool(mon.current_hp * 10 <= mon.max_hp * 7 or mon.status
                   or not any(pp > 0 and battle.MOVE_DATA.get(mid, ('', 0, 0))[1] > 0
                              for mid, pp in mon.moves))
    if not training:
        healing |= not move_pp
        if (state.map_bank, state.map_num) != (7, 5):
            healing |= any(p.current_hp < p.max_hp for p in state.party)
    result['counter'] = dict(slot=slot, species=mon.species_name, level=mon.level,
                             target_level=target, hp=mon.current_hp, max_hp=mon.max_hp,
                             water_counter_move=move, water_counter_pp=move_pp)
    blockers = result['blockers']
    if mon.level < target:
        blockers.append('underleveled' if training_enabled else 'training_disabled')
    if not move:
        blockers.append('missing_counter_move')
    if healing or heal_pending:
        blockers.append('healing_needed')
    if slot != 0:
        blockers.append('counter_not_leading')
    if state.in_battle:
        blockers.append('in_battle')
    if losses >= 2:
        blockers.append('gym_loss_limit')
    result['ready'] = not blockers
    return result


def next_gym_readiness(state, training_enabled, heal_pending=False, losses=0):
    if not state.has_cascade_badge:
        return misty_readiness(state, training_enabled, heal_pending, losses)
    if not (state.badges & 4):
        from .story import surge_counter
        result = dict(leader='Lt. Surge', ready=False, assessment='preparation_policy',
                      counter=None, blockers=[], prerequisites=dict(state.story_flags))
        plan = surge_counter(state)
        if plan is None:
            result['blockers'].append('no_party')
            return result
        slot, mon, target = plan
        attacks = [(mid, pp) for mid, pp in mon.moves if mid in battle.MOVE_DATA
                   and battle.MOVE_DATA[mid][1] > 0
                   and battle.type_effectiveness(battle.MOVE_DATA[mid][0], ('electric',)) >= 1]
        result['counter'] = dict(slot=slot, species=mon.species_name, level=mon.level,
                                 target_level=target, hp=mon.current_hp, max_hp=mon.max_hp)
        blockers = result['blockers']
        if mon.level < target:
            blockers.append('underleveled' if training_enabled else 'training_disabled')
        if not attacks:
            blockers.append('missing_neutral_or_effective_move')
        if (heal_pending or mon.current_hp * 10 <= mon.max_hp * 7 or mon.status
                or not any(pp for _, pp in attacks)
                or ((state.map_bank, state.map_num) != (9, 6) and battle.needs_healing(state.party))):
            blockers.append('healing_needed')
        if slot:
            blockers.append('counter_not_leading')
        if state.in_battle:
            blockers.append('in_battle')
        if losses:
            blockers.append('gym_loss_limit')
        result['ready'] = not blockers
        return result
    return dict(leader=None, ready=None, assessment='beyond_verified_preparation_support')


class ProgressTracker:
    def __init__(self, emit):
        self.emit = emit
        self.current = None
        self.initial_badges = None
        self.steps_by_location = Counter()
        self.steps_by_activity = Counter()
        self.steps_by_position = Counter()
        self.transitions = 0
        self.unchanged_position_steps = 0
        self.observed_steps = 0

    def observe(self, step, state, region=None, readiness=None, activity='navigation'):
        location = dict(map=state.map_name, bank=state.map_bank, number=state.map_num,
                        x=state.player_x, y=state.player_y,
                        region=list(region) if region is not None else None)
        snapshot = dict(step=step, location=location, confirmed_badges=state.badges,
                        badge_count=state.badge_count, in_battle=state.in_battle,
                        gym_readiness=readiness, activity=activity, story_flags=dict(state.story_flags))
        if self.initial_badges is None:
            self.initial_badges = state.badges
        previous = self.current
        if previous is not None:
            delta = step - previous['step']
            if delta < 0:
                raise ValueError('progress steps must be monotonic')
            old = previous['location']
            # Keep unknown regions explicit; do not infer west/east from map name.
            key = (old['map'], old['bank'], old['number'],
                   tuple(old['region']) if old['region'] is not None else None)
            self.steps_by_location[key] += delta
            self.steps_by_position[(old['map'], old['x'], old['y'])] += delta
            self.steps_by_activity[previous['activity']] += delta
            self.observed_steps += delta
            if all(old[k] == location[k] for k in ('bank', 'number', 'x', 'y')):
                self.unchanged_position_steps += delta
            map_changed = (old['bank'], old['number']) != (location['bank'], location['number'])
            region_changed = (old['region'] is not None and location['region'] is not None
                              and old['region'] != location['region'])
            if map_changed or region_changed:
                self.transitions += 1
                self.emit('transitions', dict(step=step, source=old, destination=location))
        self.current = snapshot
        if (previous is None or step // 100 != previous['step'] // 100
                or previous['confirmed_badges'] != state.badges
                or previous['activity'] != activity
                or previous['gym_readiness'] != readiness
                or previous['location'] != location):
            self.emit('progress', snapshot)

    def summary(self):
        return dict(current=self.current, initial_badges=self.initial_badges,
                    badges_gained=(self.current['confirmed_badges'] & ~self.initial_badges)
                    if self.current else 0,
                    region_transitions=self.transitions, observed_steps=self.observed_steps,
                    unchanged_position_steps=self.unchanged_position_steps,
                    steps_by_activity=dict(self.steps_by_activity),
                    top_positions=[dict(map=k[0], x=k[1], y=k[2], steps=n)
                                   for k, n in self.steps_by_position.most_common(20)],
                    steps_by_location=[dict(map=k[0], bank=k[1], number=k[2], region=k[3], steps=n)
                                       for k, n in self.steps_by_location.most_common()])
