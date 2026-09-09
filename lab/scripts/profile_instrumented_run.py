"""Analyze observed action-boundary transitions; never execute gameplay.

Usage: python scripts/profile_instrumented_run.py RUN_DIRECTORY OUTPUT_JSON
"""
import json
import sys
from collections import Counter
from pathlib import Path


def center_excursions(transitions, end_step):
    """Route 4 departure -> observed Center entry -> Route 4 return.

    Includes walking and Center actions, but excludes the departure action
    itself (the transition is observed after that action). Unfinished trips
    are retained separately instead of inventing a return.
    """
    completed, pending = [], None
    for row in transitions:
        source, dest = row['source'], row['destination']
        src = (source['bank'], source['number'])
        dst = (dest['bank'], dest['number'])
        if src == dst:
            continue
        if src == (3, 22):
            pending = dict(departure_step=row['step'], center_entries=[], center_steps=0)
        if pending is None:
            continue
        if dst == (7, 3):
            pending['center_entries'].append(row['step'])
        if src == (7, 3) and pending['center_entries']:
            pending['center_steps'] += row['step'] - pending['center_entries'][-1]
        if dst == (3, 22):
            if pending['center_entries']:
                pending['return_step'] = row['step']
                pending['steps'] = row['step'] - pending['departure_step']
                completed.append(pending)
            pending = None
    if pending:
        pending['observed_until_step'] = end_step
        pending['observed_steps'] = end_step - pending['departure_step']
    return dict(completed=completed, unfinished=pending,
                complete_trip_steps=sum(t['steps'] for t in completed))


def stationary_spans(events, final):
    """Position-stable intervals; may include useful battle/dialogue work."""
    spans, current = [], None
    for event in [*events, final]:
        loc = event['location']
        key = (loc['bank'], loc['number'], loc['x'], loc['y'])
        if current is None or key != current['key']:
            if current:
                current['end_step'] = event['step']
                current['steps'] = event['step'] - current['start_step']
                spans.append(current)
            current = dict(key=key, location=loc, start_step=event['step'])
    if current:
        current['end_step'] = final['step']
        current['steps'] = final['step'] - current['start_step']
        spans.append(current)
    return sorted(spans, key=lambda r: r['steps'], reverse=True)[:20]


def analyze(directory):
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    def rows(kind):
        paths = list((directory / 'metrics').glob(f'*_{kind}.jsonl'))
        if len(paths) != 1:
            raise ValueError(f'Expected one {kind} log; got {len(paths)}')
        return [json.loads(line) for line in paths[0].read_text().splitlines()]
    events, transitions = rows('progress'), rows('transitions')
    p = summary['progress']
    if sum(r['steps'] for r in p['steps_by_location']) != summary['steps']:
        raise ValueError('Location costs do not reconcile with total steps')
    if sum(p['steps_by_activity'].values()) != summary['steps']:
        raise ValueError('Activity costs do not reconcile with total steps')
    fossil = Counter()
    for start, end in zip(events, [*events[1:], p['current']]):
        loc = start['location']
        if loc['map'] == 'MT MOON B 2F' and (loc['x'], loc['y']) == (13, 12):
            fossil['battle' if start['in_battle'] else 'outside_battle'] += end['step'] - start['step']
    excursions = center_excursions(transitions, summary['steps'])
    for trip in excursions['completed']:
        trip['departure_readiness'] = next(
            e['gym_readiness'] for e in reversed(events) if e['step'] <= trip['departure_step'])
    return dict(seed=summary['seed'], total_steps=summary['steps'], success=summary['success'],
                elapsed_seconds=summary['elapsed_seconds'], progress=p,
                fossil_hotspot_steps=dict(fossil),
                center_excursions=excursions,
                longest_position_spans=stationary_spans(events, p['current']),
                transitions=transitions,
                caveats=['Costs use harness actions, not frames or elapsed time.',
                         'Activity is observed intent at action boundaries; an action can contain multiple inputs.',
                         'Stationary spans include the action that leaves the tile and can include useful work.',
                         'A Center visit is not proof healing was necessary or completed.'])


if __name__ == '__main__':
    result = analyze(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('seed', 'total_steps', 'success', 'center_excursions')}, indent=2))
