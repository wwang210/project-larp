"""Summarize exact task costs and sampled hotspots without inventing step counts.

Usage: python scripts/profile_run.py RUN_DIRECTORY LOG_FILE OUTPUT_JSON
New runs additionally contain exact per-action progress in their metrics summary.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path


def profile(directory, logfile):
    directory = Path(directory)
    summary = json.loads((directory / 'summary.json').read_text())
    tasks = [json.loads(line) for path in sorted((directory / 'metrics').glob('*_tasks.jsonl'))
             for line in path.read_text().splitlines() if line.strip()]
    by_task = Counter()
    for task in tasks:
        by_task[(task['task_type'], task['target'], task['success'])] += task['steps']
    samples = []
    for line in Path(logfile).read_text(errors='replace').splitlines():
        match = re.match(r'PROGRESS (\d+) (.+?) \((\d+), (\d+)\)', line)
        if match:
            step, name, x, y = match.groups()
            samples.append(dict(step=int(step), map=name, x=int(x), y=int(y)))
    hotspots = Counter((s['map'], s['x'], s['y']) for s in samples)
    changes = [dict(step=b['step'], source=a['map'], destination=b['map'])
               for a, b in zip(samples, samples[1:]) if a['map'] != b['map']]
    return dict(total_steps=summary['steps'], success=summary['success'],
                task_steps_accounted=sum(t['steps'] for t in tasks),
                task_costs=[dict(type=k[0], target=k[1], success=k[2], steps=n)
                            for k, n in by_task.most_common()],
                exact_top_positions=summary.get('top_positions', []),
                sampled_hotspots=[dict(map=k[0], x=k[1], y=k[2], observations=n)
                                  for k, n in hotspots.most_common()],
                sampled_map_changes=changes, sample_count=len(samples),
                limitations=['Location samples are 200 steps apart; counts are observations, not steps.',
                             'Sampled map changes omit round trips between samples.',
                             'Task steps are exact but include movement, battles, dialogue and preparation.',
                             'Top positions are exact pre-action visits; unchanged position does not imply waste.'],
                progress=summary.get('progress'))


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    result = profile(sys.argv[1], sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
