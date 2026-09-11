"""Explicit JSON snapshots for reproducing transient navigation failures.

Unlike the reusable map cache, these retain blocked edges, pending exits,
visit counts and previous actions. They are run-specific debugging evidence.
No pickle or executable deserialization is used.
"""
import hashlib
import json
from pathlib import Path


def encode(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {'type': 'dict', 'items': [[encode(k), encode(v)] for k, v in value.items()]}
    for cls, name in ((tuple, 'tuple'), (list, 'list'), (frozenset, 'frozenset'), (set, 'set')):
        if isinstance(value, cls):
            return {'type': name, 'items': [encode(v) for v in value]}
    raise TypeError(f'Unsupported snapshot type: {type(value).__name__}')


def decode(value):
    if not isinstance(value, dict):
        return value
    kind, items = value['type'], value['items']
    if kind == 'dict':
        return {decode(k): decode(v) for k, v in items}
    constructors = {'tuple': tuple, 'list': list, 'set': set, 'frozenset': frozenset}
    return constructors[kind](decode(v) for v in items)


def source_hash():
    return hashlib.sha256(Path(__file__).with_name('frontier.py').read_bytes()).hexdigest()


def save_navigation(harness, path, state_path=None):
    names = ('_nav_stuck_steps', '_battle_stale', '_battle_stall', '_battle_stale_steps',
             '_battle_sig', '_battle_no_progress', '_battle_sig_wd')
    data = dict(frontier_sha256=source_hash(), total_steps=harness.total_steps,
                # The runner replaces save_cache with an output-path callback.
                # Preserve planner data, leaving process-local methods intact.
                planner=encode({k: v for k, v in vars(harness._nav_planner).items()
                                if not callable(v)}),
                harness=encode({n: getattr(harness, n) for n in names if hasattr(harness, n)}))
    if state_path is not None:
        data['game_sha256'] = hashlib.sha256(Path(state_path).read_bytes()).hexdigest()
    Path(path).write_text(json.dumps(data))


def restore_navigation(harness, path, allow_source_change=False, state_path=None):
    data = json.loads(Path(path).read_text())
    if data['frontier_sha256'] != source_hash() and not allow_source_change:
        raise ValueError('Navigation runtime snapshot requires the same frontier source')
    if (state_path is not None and data.get('game_sha256') is not None
            and data['game_sha256'] != hashlib.sha256(Path(state_path).read_bytes()).hexdigest()):
        raise ValueError('Game state and navigation snapshot are not a matching pair')
    harness._nav_planner.__dict__.update(decode(data['planner']))
    for name, value in decode(data['harness']).items():
        if not name.startswith(('_nav_', '_battle_')):
            raise ValueError('Unexpected harness snapshot field')
        setattr(harness, name, value)
