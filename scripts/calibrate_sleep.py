#!/usr/bin/env python3
"""
Calibrate DLIO_SLEEP_TIME and computation_time from a pytorch dataloader benchmark run.

Parses dlio.log for per-batch data loading time, and .pfw trace files for compute time.

Usage:
    python scripts/calibrate_sleep.py <pytorch_run_dir>

Output:
    DLIO_SLEEP_TIME=0.3017     -> set in run_benchmark_suite.py
    computation_time=0.3304    -> set in configs/resnet_h100.yaml (train.computation_time.mean)
"""

import argparse
import gzip
import json
import glob
import os
import re
import sys
import zlib

# dlio.log pattern: Rank 0 step 1: loaded 200 samples in 1.0012 s
LOADED_RE = re.compile(
    r'Rank\s+(\d+)\s+step\s+(\d+):\s+loaded\s+(\d+)\s+samples\s+in\s+([\d.]+)\s+s'
)

# PFW event for compute time
COMPUTE_EVENT = ('ai_framework', 'TorchFramework.compute')


def parse_loaded_times(log_path, warmup_steps=3):
    """Parse dlio.log for per-batch loaded times. Skips warmup and last step."""
    loaded = {}  # step -> time_sec

    with open(log_path, 'r') as f:
        for line in f:
            m = LOADED_RE.search(line)
            if m:
                step = int(m.group(2))
                loaded[step] = float(m.group(4))

    if not loaded:
        return []

    sorted_steps = sorted(loaded.keys())
    last_step = sorted_steps[-1]
    skip = set(sorted_steps[:warmup_steps])
    skip.add(last_step)
    return [loaded[s] for s in sorted_steps if s not in skip]


def read_compute_durations(filepath, warmup_steps=3):
    """Read a .pfw/.pfw.gz file and extract TorchFramework.compute durations (microseconds)."""
    if filepath.endswith('.gz'):
        open_func = gzip.open
        mode = 'rt'
    else:
        open_func = open
        mode = 'r'

    compute_events = []
    loop_iter_starts = {}

    try:
        with open_func(filepath, mode) as f:
            for line in f:
                line = line.strip()
                if not line or line in ('[', ']'):
                    continue
                if line.endswith(','):
                    line = line[:-1]
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue

                cat = event.get('cat', '')
                name = event.get('name', '')

                if cat == 'data_loader' and name == 'loop.iter':
                    step = event.get('args', {}).get('step')
                    ts = event.get('ts', 0)
                    if step is not None:
                        loop_iter_starts[int(step)] = ts

                if cat == COMPUTE_EVENT[0] and name == COMPUTE_EVENT[1] and 'dur' in event:
                    compute_events.append(event)

    except (EOFError, OSError, zlib.error) as e:
        print(f"  Warning: partial read of '{os.path.basename(filepath)}': {e}", file=sys.stderr)

    if not compute_events:
        return []

    # Build skip ranges
    skip_ranges = []
    if loop_iter_starts:
        sorted_steps = sorted(loop_iter_starts.keys())
        last_step = sorted_steps[-1]
        skip_steps = set(sorted_steps[:warmup_steps])
        skip_steps.add(last_step)

        max_ts = max((e.get('ts', 0) + e.get('dur', 0)) for e in compute_events)
        step_boundaries = {}
        for i, step in enumerate(sorted_steps):
            start = loop_iter_starts[step]
            end = loop_iter_starts[sorted_steps[i + 1]] if i + 1 < len(sorted_steps) else max_ts
            step_boundaries[step] = (start, end)

        skip_ranges = [step_boundaries[s] for s in skip_steps if s in step_boundaries]

    durations = []
    for event in compute_events:
        ts = event.get('ts', 0)
        dur = event.get('dur', 0)
        event_mid = ts + dur / 2
        if skip_ranges and any(s <= event_mid <= e for s, e in skip_ranges):
            continue
        durations.append(dur)

    return durations


def print_stats(label, values, unit='s'):
    """Print statistics and return mean."""
    mean = sum(values) / len(values)
    median = sorted(values)[len(values) // 2]

    print(f"\n{label} ({len(values)} steps):", file=sys.stderr)
    print(f"  Mean:   {mean:.6f} {unit}", file=sys.stderr)
    print(f"  Median: {median:.6f} {unit}", file=sys.stderr)
    print(f"  Min:    {min(values):.6f} {unit}", file=sys.stderr)
    print(f"  Max:    {max(values):.6f} {unit}", file=sys.stderr)
    return mean


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate DLIO_SLEEP_TIME and computation_time from a pytorch dataloader run"
    )
    parser.add_argument(
        "run_dir",
        help="Path to the pytorch run output directory containing dlio.log and .pfw/.pfw.gz files"
    )
    parser.add_argument(
        "--warmup-steps", type=int, default=3,
        help="Number of initial steps to skip (default: 3)"
    )
    args = parser.parse_args()

    run_dir = args.run_dir
    if not os.path.isdir(run_dir):
        print(f"Error: '{run_dir}' is not a directory", file=sys.stderr)
        sys.exit(1)

    # --- DLIO_SLEEP_TIME from dlio.log ---
    log_path = os.path.join(run_dir, "dlio.log")
    if os.path.isfile(log_path):
        print(f"Parsing {log_path}", file=sys.stderr)
        loaded_times = parse_loaded_times(log_path, args.warmup_steps)
        if loaded_times:
            sleep_mean = print_stats("Per-batch data loading time", loaded_times)
            print(f"\nDLIO_SLEEP_TIME={sleep_mean:.6f}    # set in run_benchmark_suite.py")
        else:
            print("\nWarning: No 'loaded' entries found in dlio.log", file=sys.stderr)
    else:
        print(f"Warning: dlio.log not found in '{run_dir}'", file=sys.stderr)

    # --- computation_time from .pfw traces ---
    pfw_files = sorted(
        glob.glob(os.path.join(run_dir, "*.pfw"))
        + glob.glob(os.path.join(run_dir, "*.pfw.gz"))
    )

    if pfw_files:
        print(f"\nFound {len(pfw_files)} trace file(s) in {run_dir}", file=sys.stderr)
        all_compute = []
        for pfw_file in pfw_files:
            print(f"  Parsing {os.path.basename(pfw_file)}...", file=sys.stderr)
            durations = read_compute_durations(pfw_file, args.warmup_steps)
            print(f"    {len(durations)} compute events (after warmup filter)", file=sys.stderr)
            all_compute.extend(durations)

        if all_compute:
            compute_secs = [d / 1_000_000 for d in all_compute]
            compute_mean = print_stats("Per-batch compute time", compute_secs)
            print(f"computation_time={compute_mean:.6f}    # set in configs/resnet_h100.yaml (train.computation_time.mean)")
        else:
            print("\nWarning: No TorchFramework.compute events found", file=sys.stderr)
    else:
        print(f"\nWarning: No .pfw or .pfw.gz files found in '{run_dir}'", file=sys.stderr)


if __name__ == "__main__":
    main()
