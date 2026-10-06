#!/usr/bin/env python3
"""Strict JSONL summary and CUDA checks for this DFTracer revision."""
import argparse
import collections
import gzip
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('root', type=Path)
parser.add_argument('--require-gpu-timing', action='store_true')
parser.add_argument('--require-reader-traces', type=int, metavar='N')
args = parser.parse_args()
root = args.root
paths = sorted(set(root.rglob('*.pfw')) | set(root.rglob('*.pfw.gz')))
if not paths:
    raise SystemExit(f'No PFW traces under {root}')
categories = collections.Counter()
types = collections.Counter()
phases = collections.Counter()
names = collections.defaultdict(collections.Counter)
files = []
metadata = []
cuda_count = 0
timing = collections.defaultdict(collections.Counter)
for path in paths:
    count = cuda = reader = 0
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f'{path}:{line_number}: invalid JSON: {exc}')
            if not isinstance(event, dict):
                raise SystemExit(f'{path}:{line_number}: expected an event object')
            count += 1
            cat = event.get('cat', '<metadata>')
            categories[cat] += 1
            reader += cat == 'reader'
            types[str(event.get('type', '<missing>'))] += 1
            phases[str(event.get('ph', '<missing>'))] += 1
            names[cat][str(event.get('name', '<missing>'))] += 1
            if event.get('name') == 'end' and 'build' in event.get('args', {}):
                metadata.append(event)
            if str(cat).startswith('CUDA_'):
                cuda += 1
                if event.get('type') != 14:
                    raise SystemExit(f'{path}:{line_number}: wrong CUDA event type')
                if not event.get('name') or event.get('ts', -1) < 0 or event.get('dur', -1) < 0:
                    raise SystemExit(f'{path}:{line_number}: invalid CUDA name/timestamp/duration')
                timing[cat]['events'] += 1
                timing[cat]['zero_timestamp'] += event.get('ts') == 0
                timing[cat]['zero_duration'] += event.get('dur') == 0
    files.append({'path': str(path), 'bytes': path.stat().st_size, 'events': count, 'cuda_events': cuda, 'reader_events': reader})
    cuda_count += cuda
required = {'CUDA_RUNTIME_API', 'CUDA_KERNEL', 'CUDA_MEMCPY'}
missing = required - categories.keys()
if missing:
    raise SystemExit(f'Missing CUDA categories: {sorted(missing)}')
if not any(e['args']['build'].get('cuda') == 1 for e in metadata):
    raise SystemExit('No finalized trace metadata with build.cuda=1')
reader_trace_count = sum(f['reader_events'] > 0 and f['cuda_events'] == 0 for f in files)
if args.require_reader_traces is not None and reader_trace_count != args.require_reader_traces:
    raise SystemExit(f'Expected {args.require_reader_traces} nonempty reader traces; found {reader_trace_count}')
gpu_timing_ok = timing['CUDA_KERNEL']['zero_duration'] < timing['CUDA_KERNEL']['events']
result = {
    'files': files, 'reader_trace_count': reader_trace_count, 'total_events': sum(categories.values()), 'cuda_events': cuda_count,
    'categories': dict(sorted(categories.items())), 'types': dict(sorted(types.items())),
    'phases': dict(sorted(phases.items())), 'dftracer_metadata': metadata,
    'top_names': {cat: counts.most_common(10) for cat, counts in sorted(names.items())},
    'validation': 'PASS: strict JSONL, finalized build.cuda=1, CUDA type=14, nonnegative timestamps/durations, runtime/kernel/memcpy present',
    'cuda_timing': {cat: dict(counts) for cat, counts in sorted(timing.items())},
    'gpu_timing_validation': 'PASS: at least one positive kernel duration' if gpu_timing_ok else 'FAIL: every kernel duration is zero; do not use GPU durations for performance analysis',
}
print(json.dumps(result, indent=2))

if args.require_gpu_timing and not gpu_timing_ok:
    raise SystemExit(2)
