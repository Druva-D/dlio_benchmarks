#!/usr/bin/env python3
"""
Event Interference Analyzer
Analyzes overlaps and interference between compute, getitem, and yield events in PFW files.
"""

import json
import os
import glob
import gzip
import zlib
import logging
import numpy as np
import argparse
import sys
import csv
import time
from functools import wraps
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Import event configuration
from event_config import EVENT_MAPPINGS, matches_event, get_event_types, OVERLAP_ANALYSIS_EVENTS

# Dask for parallel processing
try:
    from dask import delayed, compute
    from dask.diagnostics import ProgressBar
    from dask.distributed import LocalCluster, Client
    import dask
    import multiprocessing
    DASK_AVAILABLE = True
    DASK_DISTRIBUTED_AVAILABLE = True
    print("Success: Dask and Dask Distributed are available for parallel processing.")
except ImportError:
    DASK_AVAILABLE = False
    DASK_DISTRIBUTED_AVAILABLE = False
    multiprocessing = None
    LocalCluster = None
    Client = None
    print("Warning: Dask not available. Install with 'pip install dask[complete]' for parallel processing.")

# plotting (non-interactive backend)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def timer(func):
    """Decorator to time function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        elapsed = end_time - start_time

        # Format time appropriately
        if elapsed < 1:
            time_str = f"{elapsed*1000:.2f} ms"
        elif elapsed < 60:
            time_str = f"{elapsed:.2f} s"
        else:
            minutes = int(elapsed // 60)
            seconds = elapsed % 60
            time_str = f"{minutes}m {seconds:.2f}s"

        print(f"  ⏱  {func.__name__}: {time_str}")
        return result
    return wrapper


@dataclass(frozen=True)
class Event:
    """Represents a single event with timing information."""
    name: str
    cat: str
    ts: float  # timestamp in microseconds
    dur: float  # duration in microseconds
    pid: int
    tid: int

    @property
    def start(self) -> float:
        """Start time of the event."""
        return self.ts

    @property
    def end(self) -> float:
        """End time of the event."""
        return self.ts + self.dur

    def overlaps_with(self, other: 'Event') -> bool:
        """Check if this event overlaps with another event."""
        return not (self.end <= other.start or self.start >= other.end)

    def overlap_duration(self, other: 'Event') -> float:
        """Calculate the duration of overlap with another event."""
        if not self.overlaps_with(other):
            return 0.0
        return min(self.end, other.end) - max(self.start, other.start)


@timer
def read_events_from_pfw(filepath: str, skip_first_last_step: bool = True, warmup_steps: int = 2) -> Dict[str, List[Event]]:
    """
    Read PFW file and extract events based on EVENT_MAPPINGS configuration.

    Args:
        filepath: Path to the PFW file (.pfw or .pfw.gz)
        skip_first_last_step: If True, exclude events from warmup and last steps
        warmup_steps: Number of initial steps to skip (default: 2)

    Returns:
        Dictionary mapping event types to lists of Event objects
    """
    # Initialize event lists for all configured event types
    events_by_type = {event_type: [] for event_type in get_event_types()}

    try:
        # Determine if file is gzipped
        if filepath.endswith('.gz'):
            open_func = gzip.open
            mode = 'rt'
        else:
            open_func = open
            mode = 'r'

        if skip_first_last_step:
            all_events = []
            # Collect loop.iter start times to define step boundaries
            loop_iter_starts = {}  # step -> ts

            try:
                with open_func(filepath, mode) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event_data = json.loads(line)
                            if all(k in event_data for k in ['name', 'cat', 'ts', 'dur', 'pid', 'tid']):
                                all_events.append(event_data)
                            if (event_data.get('cat') == 'data_loader'
                                    and event_data.get('name') == 'loop.iter'):
                                step = event_data.get('args', {}).get('step')
                                ts = event_data.get('ts', 0)
                                if step is not None:
                                    loop_iter_starts[step] = ts
                        except json.JSONDecodeError:
                            continue
            except (EOFError, OSError, zlib.error) as e:
                print(f"    Warning: partial read of '{os.path.basename(filepath)}': {e}")

            # Build step boundaries from consecutive loop.iter starts
            step_boundaries = {}
            if loop_iter_starts:
                sorted_steps = sorted(loop_iter_starts.keys())
                for i, step in enumerate(sorted_steps):
                    start = loop_iter_starts[step]
                    if i + 1 < len(sorted_steps):
                        end = loop_iter_starts[sorted_steps[i + 1]]
                    else:
                        end = max((e.get('ts', 0) + e.get('dur', 0)) for e in all_events) if all_events else start
                    step_boundaries[step] = (start, end)

            skip_ranges = []
            if step_boundaries:
                sorted_steps = sorted(step_boundaries.keys())
                last_step = sorted_steps[-1]
                skip_steps = set(sorted_steps[:warmup_steps])
                skip_steps.add(last_step)
                skip_ranges = [step_boundaries[s] for s in skip_steps if s in step_boundaries]

            skipped = 0
            for event_data in all_events:
                ts = event_data.get('ts', 0)
                dur = event_data.get('dur', 0)
                event_mid = ts + dur / 2
                in_skip = False
                for (s_start, s_end) in skip_ranges:
                    if s_start <= event_mid <= s_end:
                        in_skip = True
                        break
                if in_skip:
                    skipped += 1
                    continue

                for event_type, matcher in EVENT_MAPPINGS.items():
                    if matches_event(event_data, matcher):
                        events_by_type[event_type].append(Event(
                            name=event_data['name'],
                            cat=event_data['cat'],
                            ts=event_data['ts'],
                            dur=event_data['dur'],
                            pid=event_data['pid'],
                            tid=event_data['tid']
                        ))
                        break

            if skip_ranges and step_boundaries:
                skipped_list = sorted(skip_steps)
                print(f"    Step filtering: skipped steps {skipped_list}, "
                      f"removed {skipped} events")
        else:
            with open_func(filepath, mode) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        event_data = json.loads(line)

                        # Skip events without required fields
                        if not all(k in event_data for k in ['name', 'cat', 'ts', 'dur', 'pid', 'tid']):
                            continue

                        # Check each event type
                        for event_type, matcher in EVENT_MAPPINGS.items():
                            if matches_event(event_data, matcher):
                                events_by_type[event_type].append(Event(
                                    name=event_data['name'],
                                    cat=event_data['cat'],
                                    ts=event_data['ts'],
                                    dur=event_data['dur'],
                                    pid=event_data['pid'],
                                    tid=event_data['tid']
                                ))
                                break  # Event matched, no need to check other types

                    except json.JSONDecodeError:
                        continue

    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)
    except (EOFError, OSError, zlib.error) as e:
        # Handle truncated/corrupted gzip files gracefully — use partial data
        print(f"    Warning: partial read of '{os.path.basename(filepath)}': {e}")
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)

    return events_by_type


@timer
def read_events_from_folder(folder_path: str, use_dask: bool = True, num_workers: Optional[int] = None, skip_first_last_step: bool = True, warmup_steps: int = 2) -> Dict[str, List[Event]]:
    """
    Read all PFW files from a folder and aggregate events.
    Uses Dask for parallel processing when available.

    Args:
        folder_path: Path to folder containing .pfw or .pfw.gz files
        use_dask: Whether to use Dask for parallel processing (default: True)
        num_workers: Number of parallel workers to use (default: None = use all CPU cores)
        skip_first_last_step: If True, exclude events from warmup and last steps
        warmup_steps: Number of initial steps to skip (default: 2)

    Returns:
        Dictionary mapping event types to lists of Event objects
    """
    # Find all .pfw and .pfw.gz files
    pfw_files = glob.glob(os.path.join(folder_path, '*.pfw'))
    pfw_gz_files = glob.glob(os.path.join(folder_path, '*.pfw.gz'))
    all_files = sorted(pfw_files + pfw_gz_files)

    if not all_files:
        print(f"Error: No .pfw or .pfw.gz files found in '{folder_path}'")
        sys.exit(1)

    print(f"Found {len(all_files)} PFW files in '{os.path.basename(folder_path)}'")

    # Initialize aggregated events dictionary
    aggregated_events = {event_type: [] for event_type in get_event_types()}

    # Use Dask for parallel processing if available and enabled
    if DASK_AVAILABLE and use_dask and len(all_files) > 1:
        # Determine number of workers
        if num_workers is None:
            num_workers = multiprocessing.cpu_count()

        print(f"Processing {len(all_files)} files in parallel using Dask ({num_workers} workers)...")

        # Create delayed tasks for each file
        delayed_tasks = [delayed(read_events_from_pfw)(filepath, skip_first_last_step=skip_first_last_step, warmup_steps=warmup_steps) for filepath in all_files]

        # Use distributed scheduler if available, otherwise fall back to threads
        if DASK_DISTRIBUTED_AVAILABLE:
            # Create a local cluster with specified number of workers
            cluster = LocalCluster(
                n_workers=num_workers,
                threads_per_worker=1,
                silence_logs=logging.ERROR,
                dashboard_address=None  # Disable dashboard for cleaner output
            )
            client = cluster.get_client()

            print(f"Dask cluster started: {cluster}")

            try:
                # Compute all tasks in parallel using distributed scheduler
                with ProgressBar():
                    results = compute(*delayed_tasks, scheduler=client)
            finally:
                # Clean up cluster
                client.close()
                cluster.close()
        else:
            # Fall back to threaded scheduler
            with dask.config.set(num_workers=num_workers):
                # Compute all tasks in parallel with progress bar
                with ProgressBar():
                    results = compute(*delayed_tasks, scheduler='threads')

        # Aggregate results
        for events_dict in results:
            for event_type in get_event_types():
                aggregated_events[event_type].extend(events_dict[event_type])
    else:
        # Sequential processing (fallback)
        if not DASK_AVAILABLE and use_dask:
            print(f"Processing files sequentially (Dask not available)...")
        else:
            print(f"Processing files sequentially...")

        for filepath in all_files:
            events_dict = read_events_from_pfw(filepath, skip_first_last_step=skip_first_last_step, warmup_steps=warmup_steps)
            for event_type in get_event_types():
                aggregated_events[event_type].extend(events_dict[event_type])

    # Print summary
    summary_parts = [f"{len(aggregated_events[et])} {et}" for et in get_event_types()]
    print(f"Total: {', '.join(summary_parts)} events")

    return aggregated_events


@timer
def find_overlapping_getitems(getitem_events: List[Event]) -> Dict[Event, Set[Event]]:
    """
    Find getitem events that overlap with each other using an efficient sweep-line approach.

    Returns:
        Dictionary mapping each getitem event to the set of other getitem events it overlaps with
    """
    if not getitem_events:
        return {}

    overlap_map = defaultdict(set)

    # Sort events by start time
    sorted_events = sorted(getitem_events, key=lambda e: e.start)

    # For each event, maintain a list of active events (those that haven't ended yet)
    for i, event1 in enumerate(sorted_events):
        # Check only events that started before event1 and might still be active
        for j in range(i - 1, -1, -1):
            event2 = sorted_events[j]
            # If event2 ends before event1 starts, no earlier event can overlap
            if event2.end <= event1.start:
                break

            # event2 overlaps with event1
            overlap_map[event1].add(event2)
            overlap_map[event2].add(event1)

    return overlap_map


@timer
def find_event_getitem_overlaps(target_events: List[Event], getitem_events: List[Event],
                                 event_type_name: str) -> Dict[Event, List[Event]]:
    """
    Find getitem events that overlap with each target event using sorted index approach.
    This is a generic function that works for any event type (compute, yield, memory_transfer, etc.).

    Args:
        target_events: List of events to find overlaps for
        getitem_events: List of getitem events to check against
        event_type_name: Name of the event type (for logging purposes)

    Returns:
        Dictionary mapping each target event to the list of getitem events it overlaps with
    """
    if not target_events or not getitem_events:
        return {}

    overlap_map = {}

    # Sort both lists by start time
    sorted_target = sorted(target_events, key=lambda e: e.start)
    sorted_getitem = sorted(getitem_events, key=lambda e: e.start)

    # For each target event, use indexed approach to find candidate getitems
    getitem_idx = 0

    for target_event in sorted_target:
        overlapping_getitems = []

        # Move the index backward if needed to catch getitems that started earlier
        while getitem_idx > 0 and sorted_getitem[getitem_idx - 1].end > target_event.start:
            getitem_idx -= 1

        # Start from getitem_idx and check all getitems that could potentially overlap
        for i in range(getitem_idx, len(sorted_getitem)):
            getitem = sorted_getitem[i]

            # If getitem starts after target ends, no more overlaps possible
            if getitem.start >= target_event.end:
                break

            # Check if there's an overlap
            if target_event.overlaps_with(getitem):
                overlapping_getitems.append(getitem)

            # Update index to start checking from here for next target event
            if getitem.end <= target_event.start and i >= getitem_idx:
                getitem_idx = i + 1

        if overlapping_getitems:
            overlap_map[target_event] = overlapping_getitems

    return overlap_map


@timer
def find_compute_getitem_overlaps(compute_events: List[Event], getitem_events: List[Event]) -> Dict[Event, List[Event]]:
    """
    Find getitem events that overlap with each compute event using sorted index approach.

    DEPRECATED: Use find_event_getitem_overlaps instead.

    Returns:
        Dictionary mapping each compute event to the list of getitem events it overlaps with
    """
    return find_event_getitem_overlaps(compute_events, getitem_events, 'compute')


@timer
def find_yield_getitem_overlaps(yield_events: List[Event], getitem_events: List[Event]) -> Dict[Event, List[Event]]:
    """
    Find getitem events that overlap with each yield event using sorted index approach.

    DEPRECATED: Use find_event_getitem_overlaps instead.

    Returns:
        Dictionary mapping each yield event to the list of getitem events it overlaps with
    """
    return find_event_getitem_overlaps(yield_events, getitem_events, 'yield')


@timer
def find_memory_transfer_getitem_overlaps(memory_transfer_events: List[Event], getitem_events: List[Event]) -> Dict[Event, List[Event]]:
    """
    Find getitem events that overlap with each memory_transfer event using sorted index approach.

    DEPRECATED: Use find_event_getitem_overlaps instead.

    Returns:
        Dictionary mapping each memory_transfer event to the list of getitem events it overlaps with
    """
    return find_event_getitem_overlaps(memory_transfer_events, getitem_events, 'memory_transfer')


def calculate_max_concurrent_events(events: List[Event]) -> int:
    """
    Calculate the maximum number of events that are active at the same time.
    Uses a sweep-line algorithm with event start/end times.

    Args:
        events: List of events to analyze

    Returns:
        Maximum number of concurrent events
    """
    if not events:
        return 0

    # Create list of time points: (time, is_start, event)
    # is_start: True for start, False for end
    time_points = []
    for event in events:
        time_points.append((event.start, True, event))
        time_points.append((event.end, False, event))

    # Sort by time, with starts before ends at the same time
    time_points.sort(key=lambda x: (x[0], not x[1]))

    current_concurrent = 0
    max_concurrent = 0

    for time, is_start, event in time_points:
        if is_start:
            current_concurrent += 1
            max_concurrent = max(max_concurrent, current_concurrent)
        else:
            current_concurrent -= 1

    return max_concurrent


@timer
def analyze_max_concurrent_getitems(getitem_overlap_map: Dict[Event, Set[Event]],
                                   overlap_maps: Dict[str, Dict[Event, List[Event]]]) -> Dict:
    """
    Analyze the maximum number of concurrent getitem events.

    For all event types that overlap with getitems, determine how many
    getitems are maximally running at the same time using a sweep-line algorithm.

    Args:
        getitem_overlap_map: Mapping of getitem-to-getitem overlaps
        overlap_maps: Dictionary mapping event types to their overlap maps

    Returns:
        Dictionary with keys for each event type containing analysis results
    """
    results = {}

    # Analyze each event type
    for event_type, overlap_map in overlap_maps.items():
        results[event_type] = []

        for event, overlapping_getitems in overlap_map.items():
            # Calculate max concurrent getitems during this event
            max_concurrent = calculate_max_concurrent_events(overlapping_getitems)

            results[event_type].append({
                'event': event,
                'num_overlapping_getitems': len(overlapping_getitems),
                'max_concurrent_getitems': max_concurrent
            })

    return results


def print_statistics(events_dict: Dict[str, List[Event]],
                    getitem_overlap_map: Dict[Event, Set[Event]],
                    overlap_maps: Dict[str, Dict[Event, List[Event]]],
                    concurrency_results: Dict,
                    output_file: Optional[str] = None):
    """Print detailed statistics about event overlaps and interference.

    Args:
        events_dict: Dictionary mapping event types to event lists
        getitem_overlap_map: Mapping of getitem-to-getitem overlaps
        overlap_maps: Dictionary mapping event types to their overlap maps
        concurrency_results: Results from concurrent getitem analysis
        output_file: Optional path to save statistics to a text file
    """

    # Function to print to both console and file
    def dual_print(text, file_handle=None):
        print(text)
        if file_handle:
            file_handle.write(text + '\n')

    # Open file if specified
    f = open(output_file, 'w') if output_file else None

    try:
        dual_print("\n" + "="*70, f)
        dual_print("EVENT INTERFERENCE ANALYSIS", f)
        dual_print("="*70, f)

        # Basic event counts
        dual_print(f"\nEvent Counts:", f)
        for event_type in get_event_types():
            count = len(events_dict[event_type])
            display_name = EVENT_MAPPINGS[event_type].display_name
            dual_print(f"  {display_name} events: {count}", f)

        # Getitem-to-Getitem overlaps
        dual_print(f"\n{'Getitem-to-Getitem Overlaps':-^70}", f)
        num_overlapping_getitems = len([e for e, overlaps in getitem_overlap_map.items() if overlaps])
        getitem_events = events_dict['getitem']
        dual_print(f"  Getitem events with overlaps: {num_overlapping_getitems} / {len(getitem_events)}", f)

        if num_overlapping_getitems > 0:
            overlap_counts = [len(overlaps) for overlaps in getitem_overlap_map.values() if overlaps]
            dual_print(f"  Average overlaps per getitem: {np.mean(overlap_counts):.2f}", f)
            dual_print(f"  Max overlaps for a single getitem: {max(overlap_counts)}", f)
            dual_print(f"  Min overlaps: {min(overlap_counts)}", f)

            # Calculate maximum concurrent getitems globally using sweep-line
            max_global_concurrent = calculate_max_concurrent_events(getitem_events)
            dual_print(f"  Max concurrent getitems (global): {max_global_concurrent}", f)

        # Event-to-Getitem overlaps (for all configured event types)
        for event_type in OVERLAP_ANALYSIS_EVENTS:
            event_list = events_dict[event_type]
            overlap_map = overlap_maps[event_type]
            display_name = EVENT_MAPPINGS[event_type].display_name

            dual_print(f"\n{f'{display_name}-to-Getitem Overlaps':-^70}", f)
            num_with_overlap = len(overlap_map)
            num_no_overlap = len(event_list) - num_with_overlap
            dual_print(f"  {display_name} events with getitem overlaps: {num_with_overlap} / {len(event_list)}", f)
            dual_print(f"  {display_name} events with NO overlaps: {num_no_overlap} / {len(event_list)}", f)

            if overlap_map:
                getitem_counts = [len(getitems) for getitems in overlap_map.values()]
                dual_print(f"  Average getitems per {event_type}: {np.mean(getitem_counts):.2f}", f)
                dual_print(f"  Max getitems overlapping with one {event_type}: {max(getitem_counts)}", f)
                dual_print(f"  Min getitems: {min(getitem_counts)}", f)

                # Total overlap duration
                total_overlap_duration = 0
                for target_event, getitems in overlap_map.items():
                    for getitem in getitems:
                        total_overlap_duration += target_event.overlap_duration(getitem)
                dual_print(f"  Total overlap duration: {total_overlap_duration/1000:.2f} ms", f)

                # Concurrency stats
                if event_type in concurrency_results:
                    max_concurrent = [r['max_concurrent_getitems'] for r in concurrency_results[event_type]]
                    if max_concurrent:
                        dual_print(f"  Max concurrent getitems during {event_type}: {max(max_concurrent)}", f)
                        dual_print(f"  Average concurrent getitems during {event_type}: {np.mean(max_concurrent):.2f}", f)

    finally:
        if f:
            f.close()


def _select_events_uniformly(events: List[Event], max_events: int) -> List[Event]:
    if len(events) <= max_events:
        return list(events)

    events_sorted = sorted(events, key=lambda e: e.start)
    indices = np.linspace(0, len(events_sorted) - 1, num=max_events, dtype=int)
    return [events_sorted[i] for i in indices]


@timer
def create_timeline_visualization(events_dict: Dict[str, List[Event]], output_dir: str,
                                  max_events: int = 300):
    """
    Create a clearer multi-panel timeline visualization showing event overlaps.

    Args:
        events_dict: Dictionary mapping event types to event lists
        output_dir: Directory to save the plot
        max_events: Maximum total events to plot across all types
    """
    os.makedirs(output_dir, exist_ok=True)

    timeline_types = ['getitem', 'compute', 'loopyield', 'memory_transfer', 'forward_pass', 'backward_pass']
    available_types = [t for t in timeline_types if events_dict.get(t)]

    if not available_types:
        print("No events to visualize")
        return

    max_per_type = max(20, max_events // max(1, len(available_types)))

    selected_by_type = {}
    for event_type in available_types:
        selected_by_type[event_type] = _select_events_uniformly(events_dict[event_type], max_per_type)

    all_selected = [e for events in selected_by_type.values() for e in events]
    min_time = min(e.start for e in all_selected)
    max_time = max(e.end for e in all_selected)

    colors = {
        'getitem': '#1f77b4',
        'compute': '#d62728',
        'loopyield': '#2ca02c',
        'memory_transfer': '#9467bd',
        'forward_pass': '#ff7f0e',
        'backward_pass': '#8c564b'
    }

    fig, axes = plt.subplots(len(available_types), 1, figsize=(20, 3 * len(available_types)), sharex=True)
    if len(available_types) == 1:
        axes = [axes]

    for ax, event_type in zip(axes, available_types):
        events = sorted(selected_by_type[event_type], key=lambda e: (e.tid, e.start))
        tids = sorted({e.tid for e in events})
        tid_to_y = {tid: idx for idx, tid in enumerate(tids)}

        for event in events:
            y = tid_to_y[event.tid]
            normalized_start = event.start - min_time
            ax.barh(
                y,
                event.dur,
                left=normalized_start,
                height=0.8,
                color=colors.get(event_type, '#7f7f7f'),
                alpha=0.7,
                edgecolor='black'
            )

        display_name = EVENT_MAPPINGS[event_type].display_name
        ax.set_title(f"{display_name} (n={len(events)})", fontsize=12, fontweight='bold')
        ax.set_ylabel("Thread ID", fontsize=10)
        ax.grid(axis='x', alpha=0.3, linestyle='--')

        if len(tids) <= 20:
            ax.set_yticks(range(len(tids)))
            ax.set_yticklabels([str(tid) for tid in tids])
        else:
            ax.set_yticks([])

    axes[-1].set_xlabel('Wall-Clock Time (μs, normalized to first event)', fontsize=12)
    axes[0].set_xlim(0, max_time - min_time)

    plt.tight_layout()

    output_file = os.path.join(output_dir, "event_timeline.png")
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"\nTimeline visualization saved to: {output_file}")


@timer
def save_overlap_data(events_dict: Dict[str, List[Event]],
                     overlap_maps: Dict[str, Dict[Event, List[Event]]],
                     getitem_overlap_map: Dict[Event, Set[Event]],
                     concurrency_results: Dict,
                     output_dir: str):
    """
    Save overlap data to CSV files for further analysis.

    Creates CSV files for each event type configured in OVERLAP_ANALYSIS_EVENTS plus:
    - getitem_overlaps.csv - Getitem events with their overlapping getitems

    Each CSV contains events with their overlapping getitems (including 0 overlaps).

    Args:
        events_dict: Dictionary mapping event types to event lists
        overlap_maps: Dictionary mapping event types to their overlap maps
        getitem_overlap_map: Mapping of getitem-to-getitem overlaps
        concurrency_results: Results from concurrent getitem analysis
        output_dir: Directory to save CSV files
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save overlaps for each configured event type
    for event_type in OVERLAP_ANALYSIS_EVENTS:
        event_list = events_dict[event_type]
        overlap_map = overlap_maps[event_type]

        # Create lookup for concurrency results
        event_concurrency = {r['event']: r for r in concurrency_results.get(event_type, [])}

        # Construct filename
        csv_file = os.path.join(output_dir, f"{event_type}_overlaps.csv")

        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                f'{event_type}_start', f'{event_type}_end', f'{event_type}_duration',
                f'{event_type}_pid', f'{event_type}_tid',
                'num_overlapping_getitems', 'max_concurrent_getitems',
                'getitem_starts', 'getitem_ends', 'getitem_durations',
                'getitem_pids', 'getitem_tids',
                'overlap_durations'
            ])

            # Write all events (including those with 0 overlaps)
            for event in event_list:
                overlapping_getitems = overlap_map.get(event, [])

                if overlapping_getitems:
                    concurrency_info = event_concurrency.get(event, {})
                    num_overlapping = concurrency_info.get('num_overlapping_getitems', len(overlapping_getitems))
                    max_concurrent = concurrency_info.get('max_concurrent_getitems', 1)

                    # Collect getitem data
                    getitem_starts = [g.start for g in overlapping_getitems]
                    getitem_ends = [g.end for g in overlapping_getitems]
                    getitem_durations = [g.dur for g in overlapping_getitems]
                    getitem_pids = [g.pid for g in overlapping_getitems]
                    getitem_tids = [g.tid for g in overlapping_getitems]
                    overlap_durations = [event.overlap_duration(g) for g in overlapping_getitems]
                else:
                    # Event with no overlaps
                    num_overlapping = 0
                    max_concurrent = 0
                    getitem_starts = []
                    getitem_ends = []
                    getitem_durations = []
                    getitem_pids = []
                    getitem_tids = []
                    overlap_durations = []

                writer.writerow([
                    event.start, event.end, event.dur,
                    event.pid, event.tid,
                    num_overlapping, max_concurrent,
                    ';'.join(map(str, getitem_starts)),
                    ';'.join(map(str, getitem_ends)),
                    ';'.join(map(str, getitem_durations)),
                    ';'.join(map(str, getitem_pids)),
                    ';'.join(map(str, getitem_tids)),
                    ';'.join(map(str, overlap_durations))
                ])

        print(f"{event_type.capitalize()} overlap data saved to: {csv_file}")

    # Save getitem-getitem overlaps
    getitem_file = os.path.join(output_dir, "getitem_overlaps.csv")
    with open(getitem_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'getitem_start', 'getitem_end', 'getitem_duration', 'getitem_pid', 'getitem_tid',
            'num_overlapping_getitems',
            'overlapping_getitem_starts', 'overlapping_getitem_ends', 'overlapping_getitem_durations',
            'overlapping_getitem_pids', 'overlapping_getitem_tids',
            'overlap_durations'
        ])

        for getitem_event, overlapping_getitems in getitem_overlap_map.items():
            if not overlapping_getitems:
                continue

            overlapping_list = list(overlapping_getitems)

            # Collect overlapping getitem data
            overlapping_starts = [g.start for g in overlapping_list]
            overlapping_ends = [g.end for g in overlapping_list]
            overlapping_durations = [g.dur for g in overlapping_list]
            overlapping_pids = [g.pid for g in overlapping_list]
            overlapping_tids = [g.tid for g in overlapping_list]
            overlap_durations = [getitem_event.overlap_duration(g) for g in overlapping_list]

            writer.writerow([
                getitem_event.start, getitem_event.end, getitem_event.dur,
                getitem_event.pid, getitem_event.tid,
                len(overlapping_getitems),
                ';'.join(map(str, overlapping_starts)),
                ';'.join(map(str, overlapping_ends)),
                ';'.join(map(str, overlapping_durations)),
                ';'.join(map(str, overlapping_pids)),
                ';'.join(map(str, overlapping_tids)),
                ';'.join(map(str, overlap_durations))
            ])

    print(f"Getitem overlap data saved to: {getitem_file}")


@timer
def create_overlap_statistics_plots(compute_getitem_map: Dict[Event, List[Event]],
                                    yield_getitem_map: Dict[Event, List[Event]],
                                    getitem_overlap_map: Dict[Event, Set[Event]],
                                    concurrency_results: Dict,
                                    output_dir: str):
    """Create plots showing overlap statistics."""
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Plot 1: Histogram of getitems overlapping with compute events
    ax1 = axes[0, 0]
    if compute_getitem_map:
        getitem_counts = [len(getitems) for getitems in compute_getitem_map.values()]
        ax1.hist(getitem_counts, bins=30, color='red', alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Concurrent Data Loading Operations', fontsize=12)
        ax1.set_ylabel('Number of Compute Events', fontsize=12)
        ax1.set_title('Data Loading Concurrency During Compute', fontsize=13, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3, linestyle='--')
    else:
        ax1.text(0.5, 0.5, 'No compute-getitem overlaps', ha='center', va='center',
                transform=ax1.transAxes, fontsize=12)

    # Plot 2: Histogram of getitems overlapping with yield events
    ax2 = axes[0, 1]
    if yield_getitem_map:
        getitem_counts = [len(getitems) for getitems in yield_getitem_map.values()]
        ax2.hist(getitem_counts, bins=30, color='green', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Concurrent Data Loading Operations', fontsize=12)
        ax2.set_ylabel('Number of Yield Events', fontsize=12)
        ax2.set_title('Data Loading Concurrency During Batch Yield', fontsize=13, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3, linestyle='--')
    else:
        ax2.text(0.5, 0.5, 'No yield-getitem overlaps', ha='center', va='center',
                transform=ax2.transAxes, fontsize=12)

    # Plot 3: Histogram of getitem-to-getitem overlaps
    ax3 = axes[1, 0]
    if getitem_overlap_map:
        overlap_counts = [len(overlaps) for overlaps in getitem_overlap_map.values() if overlaps]
        if overlap_counts:
            ax3.hist(overlap_counts, bins=30, color='blue', alpha=0.7, edgecolor='black')
            ax3.set_xlabel('Concurrent Data Loading Operations (Cross-Worker)', fontsize=12)
            ax3.set_ylabel('Number of Events', fontsize=12)
            ax3.set_title('Inter-Worker Data Loading Overlap', fontsize=13, fontweight='bold')
            ax3.grid(axis='y', alpha=0.3, linestyle='--')
        else:
            ax3.text(0.5, 0.5, 'No getitem-getitem overlaps', ha='center', va='center',
                    transform=ax3.transAxes, fontsize=12)
    else:
        ax3.text(0.5, 0.5, 'No getitem-getitem overlaps', ha='center', va='center',
                transform=ax3.transAxes, fontsize=12)

    # Plot 4: Max concurrent getitems during compute/yield
    ax4 = axes[1, 1]
    compute_concurrent = [r['max_concurrent_getitems'] for r in concurrency_results.get('compute', [])]
    yield_concurrent = [r['max_concurrent_getitems'] for r in concurrency_results.get('loopyield', [])]

    if compute_concurrent or yield_concurrent:
        data_to_plot = []
        labels = []
        if compute_concurrent:
            data_to_plot.append(compute_concurrent)
            labels.append('During\nCompute')
        if yield_concurrent:
            data_to_plot.append(yield_concurrent)
            labels.append('During\nBatch Yield')

        bp = ax4.boxplot(data_to_plot, labels=labels, patch_artist=True, whis=[5, 95])
        for patch, color in zip(bp['boxes'], ['red', 'green'][:len(data_to_plot)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax4.set_ylabel('Max Concurrent Data Loading Operations', fontsize=12)
        ax4.set_title('Peak Data Loading Concurrency During Training Phases', fontsize=13, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3, linestyle='--')
    else:
        ax4.text(0.5, 0.5, 'No concurrency data', ha='center', va='center',
                transform=ax4.transAxes, fontsize=12)

    plt.tight_layout()

    output_file = os.path.join(output_dir, "overlap_statistics.png")
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"Overlap statistics plot saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Analyze event interference and overlaps in PFW files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a single PFW file
  %(prog)s file.pfw.gz

  # Analyze a folder of PFW files
  %(prog)s folder/

  # Specify output directory
  %(prog)s folder/ -o my_analysis

  # Disable parallel processing
  %(prog)s folder/ --no-dask

  # Specify number of workers
  %(prog)s folder/ -j 8
        """
    )
    parser.add_argument('input', help='PFW file or folder to analyze')
    parser.add_argument(
        '-o', '--output',
        default='interference_analysis',
        help='Output directory for plots (default: interference_analysis)'
    )
    parser.add_argument(
        '--max-timeline-events',
        type=int,
        default=100,
        help='Maximum events to show in timeline visualization (default: 100)'
    )
    parser.add_argument(
        '--no-dask',
        action='store_true',
        help='Disable Dask parallel processing (use sequential processing)'
    )
    parser.add_argument(
        '-j', '--workers',
        type=int,
        default=None,
        metavar='N',
        help='Number of parallel workers for Dask (default: use all CPU cores)'
    )

    args = parser.parse_args()

    print("="*70)
    print("Event Interference Analyzer")
    print("="*70)

    # Read events
    print(f"\nReading events from: {args.input}")
    if os.path.isdir(args.input):
        events_dict = read_events_from_folder(
            args.input,
            use_dask=not args.no_dask,
            num_workers=args.workers
        )
    elif os.path.isfile(args.input):
        events_dict = read_events_from_pfw(args.input)
    else:
        print(f"Error: '{args.input}' is not a valid file or folder.")
        sys.exit(1)

    # Extract getitem events
    getitem_events = events_dict['getitem']
    if not getitem_events:
        print("Error: No getitem events found in input.")
        sys.exit(1)

    # Analyze overlaps
    print("\nAnalyzing event overlaps...")
    sorted_getitem = sorted(getitem_events, key=lambda e: e.start)

    print("  - Finding getitem-to-getitem overlaps...")
    getitem_overlap_map = find_overlapping_getitems(sorted_getitem)

    # Find overlaps for all configured overlap analysis event types
    overlap_maps = {}
    for event_type in OVERLAP_ANALYSIS_EVENTS:
        print(f"  - Finding {event_type}-to-getitem overlaps...")
        overlap_maps[event_type] = find_event_getitem_overlaps(
            events_dict[event_type], sorted_getitem, event_type
        )

    print("  - Analyzing concurrent getitem events...")
    concurrency_results = analyze_max_concurrent_getitems(
        getitem_overlap_map, overlap_maps
    )

    # Save overlap data to CSV files
    print(f"\n{'='*70}")
    print("SAVING OVERLAP DATA")
    print(f"{'='*70}")

    output_dir = os.path.join("plots", args.output)
    os.makedirs(output_dir, exist_ok=True)

    # Print statistics (to console and file)
    statistics_file = os.path.join(output_dir, "interference_statistics.txt")
    print_statistics(
        events_dict,
        getitem_overlap_map,
        overlap_maps,
        concurrency_results,
        output_file=statistics_file
    )
    print(f"\nStatistics saved to: {statistics_file}")

    save_overlap_data(
        events_dict,
        overlap_maps,
        getitem_overlap_map,
        concurrency_results,
        output_dir
    )

    # Create visualizations
    print(f"\n{'='*70}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*70}")

    create_timeline_visualization(
        events_dict,
        output_dir,
        max_events=args.max_timeline_events
    )

    create_overlap_statistics_plots(
        overlap_maps.get('compute', {}), overlap_maps.get('loopyield', {}), getitem_overlap_map,
        concurrency_results, output_dir
    )

    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {output_dir}")


if __name__ == '__main__':
    main()
