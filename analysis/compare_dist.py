#!/usr/bin/env python3
"""
PFW Distribution Comparator
Compares getitem time distributions and total time between two PFW files.
"""

import json
import os
import glob
import gzip
import zlib
import logging
import numpy as np
from scipy import stats
import argparse
import sys
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import event configuration
from event_config import EVENT_MAPPINGS, matches_event, get_event_types, get_display_name

# Human-readable labels for run configurations (used on x-axis)
RUN_LABEL_MAP = {
    'r1_comp_data': 'Full Pipeline\n(Disk I/O)',
    'r2_comp_loadmem': 'Memory-Preload\n(No Disk I/O)',
    'r3_comp_synth': 'Synthetic\n(No I/O Workers)',
    'comp_data': 'Full Pipeline\n(Disk I/O)',
    'comp_loadmem': 'Memory-Preload\n(No Disk I/O)',
    'comp_synth': 'Synthetic\n(No I/O Workers)',
}

def get_run_label(name: str) -> str:
    """Map a run name to a human-readable label for plot axes."""
    for key, label in RUN_LABEL_MAP.items():
        if key in name:
            return label
    return name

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
import matplotlib.cm as cm


def remove_upper_outliers(durations: List[float], threshold_multiplier: float = 3.0) -> Tuple[List[float], int, List[float]]:
    """
    Remove extreme upper outliers from duration data.
    
    Args:
        durations: List of duration values
        threshold_multiplier: Remove values > median * threshold_multiplier (default: 3.0)
    
    Returns:
        Tuple of (filtered_durations, num_removed, removed_values)
    """
    if not durations or len(durations) == 0:
        return durations, 0, []
    
    durations_array = np.array(durations)
    median = np.median(durations_array)
    threshold = median * threshold_multiplier
    
    # Keep values <= threshold (remove only upper outliers)
    mask = durations_array <= threshold
    filtered = durations_array[mask].tolist()
    removed = durations_array[~mask].tolist()
    
    return filtered, len(removed), removed


def get_cache_path(input_path: str, prefix: str) -> str:
    """Generate cache file path for a given input path in the prefix directory."""
    # Use the plots/prefix directory
    cache_dir = os.path.join("plots", prefix)
    os.makedirs(cache_dir, exist_ok=True)
    
    # Use basename for the cache filename
    basename = os.path.basename(input_path.rstrip('/'))
    cache_filename = f"{basename}_cache.csv"
    return os.path.join(cache_dir, cache_filename)


def save_cache(input_path: str, durations_dict: Dict[str, List[float]], prefix: str) -> None:
    """Save duration data to cache CSV file."""
    import csv
    cache_path = get_cache_path(input_path, prefix)
    
    try:
        with open(cache_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['event_type', 'duration'])

            # Write durations for each mapped event type
            for event_type in get_event_types():
                durations = durations_dict.get(event_type, [])
                for dur in durations:
                    writer.writerow([event_type, dur])

            # Write 'all' durations
            for dur in durations_dict.get('all', []):
                writer.writerow(['all', dur])

            # Write bytes data for memcpy events
            bytes_keys = sorted(k for k in durations_dict if k.startswith('bytes::'))
            for bytes_key in bytes_keys:
                for val in durations_dict[bytes_key]:
                    writer.writerow([bytes_key, val])

            # Write raw (cat::name) event durations for full-granularity analysis
            raw_keys = sorted(k for k in durations_dict if k.startswith('raw::'))
            for raw_key in raw_keys:
                for dur in durations_dict[raw_key]:
                    writer.writerow([raw_key, dur])

        print(f"  Cached duration data to: {cache_path}")
    except Exception as e:
        print(f"  Warning: Failed to save cache: {e}")


def load_cache(input_path: str, prefix: str) -> Optional[Dict[str, List[float]]]:
    """Load duration data from cache CSV file if it exists and is newer than the input."""
    import csv
    cache_path = get_cache_path(input_path, prefix)
    
    # Check if cache exists
    if not os.path.exists(cache_path):
        return None
    
    # Check if cache is newer than input
    try:
        cache_mtime = os.path.getmtime(cache_path)
        
        # For folders, check the newest file in the folder
        if os.path.isdir(input_path):
            pfw_files = glob.glob(os.path.join(input_path, "*.pfw")) + \
                       glob.glob(os.path.join(input_path, "*.pfw.gz"))
            if not pfw_files:
                return None
            input_mtime = max(os.path.getmtime(f) for f in pfw_files)
        else:
            input_mtime = os.path.getmtime(input_path)
        
        # If cache is older than input, invalidate it
        if cache_mtime < input_mtime:
            print(f"  Cache outdated for: {input_path}")
            return None
    except Exception as e:
        print(f"  Warning: Failed to check cache freshness: {e}")
        return None
    
    # Load cache
    try:
        durations_dict = {event_type: [] for event_type in get_event_types()}
        durations_dict['all'] = []

        with open(cache_path, 'r', newline='') as f:
            reader = csv.reader(f)
            next(reader)  # Skip header

            for row in reader:
                if len(row) != 2:
                    continue
                event_type, duration = row
                try:
                    dur_val = float(duration)
                    # Dynamically create lists for raw:: and bytes:: keys
                    if event_type not in durations_dict:
                        if event_type.startswith('raw::') or event_type.startswith('bytes::'):
                            durations_dict[event_type] = []
                        else:
                            continue
                    durations_dict[event_type].append(dur_val)
                except ValueError:
                    continue

        print(f"  Loaded cached data from: {cache_path}")
        return durations_dict
    except Exception as e:
        print(f"  Warning: Failed to load cache: {e}")
        return None


def read_pfw_file(filepath: str, skip_first_last_step: bool = True, warmup_steps: int = 3) -> Dict[str, List[float]]:
    """
    Read PFW file (regular or gzipped) and extract durations based on EVENT_MAPPINGS configuration.

    Args:
        filepath: Path to the PFW file (.pfw or .pfw.gz)
        skip_first_last_step: If True, exclude events from warmup and last steps.
        warmup_steps: Number of initial steps to skip (default: 3, removes CUDA
            warmup/autotuning from steps 1-3). Also always skips the last step.

    Returns:
        Dictionary mapping event types to duration lists (includes 'all' for all event durations)
    """
    # Initialize duration lists for all configured event types plus 'all'
    durations_by_type = {event_type: [] for event_type in get_event_types()}
    durations_by_type['all'] = []
    # Initialize bytes lists for memcpy event types (bytes::memcpy_htod, etc.)
    for et in get_event_types():
        if et.startswith('memcpy_'):
            durations_by_type[f'bytes::{et}'] = []

    try:
        # Determine if file is gzipped
        if filepath.endswith('.gz'):
            open_func = gzip.open
            mode = 'rt'  # text mode for gzip
        else:
            open_func = open
            mode = 'r'

        # If skipping first/last step, we need to collect all events first,
        # then filter by step boundaries from loop.iter timestamps.
        if skip_first_last_step:
            all_events = []
            # Collect loop.iter start times to define step boundaries
            # Step N spans from loop.iter[N].start to loop.iter[N+1].start
            loop_iter_starts = {}  # step -> ts

            try:
                with open_func(filepath, mode) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                            if 'dur' in event:
                                all_events.append(event)
                            if (event.get('cat') == 'data_loader'
                                    and event.get('name') == 'loop.iter'):
                                step = event.get('args', {}).get('step')
                                ts = event.get('ts', 0)
                                if step is not None:
                                    loop_iter_starts[step] = ts
                        except json.JSONDecodeError:
                            continue
            except (EOFError, OSError, zlib.error) as e:
                print(f"    Warning: partial read of '{os.path.basename(filepath)}': {e}")

            # Build step boundaries: step N runs from its loop.iter start
            # to the next step's loop.iter start (or end of trace for last step)
            step_boundaries = {}
            if loop_iter_starts:
                sorted_steps = sorted(loop_iter_starts.keys())
                for i, step in enumerate(sorted_steps):
                    start = loop_iter_starts[step]
                    if i + 1 < len(sorted_steps):
                        end = loop_iter_starts[sorted_steps[i + 1]]
                    else:
                        # Last step: extend to max timestamp in all events
                        end = max((e.get('ts', 0) + e.get('dur', 0)) for e in all_events) if all_events else start
                    step_boundaries[step] = (start, end)

            if step_boundaries:
                sorted_steps = sorted(step_boundaries.keys())
                last_step = sorted_steps[-1]
                # Skip first N warmup steps + last step
                skip_steps = set(sorted_steps[:warmup_steps])
                skip_steps.add(last_step)
                skip_ranges = [step_boundaries[s] for s in skip_steps if s in step_boundaries]

                skipped = 0
                for event in all_events:
                    ts = event.get('ts', 0)
                    dur = event.get('dur', 0)
                    event_mid = ts + dur / 2
                    # Skip if event midpoint falls within a skipped step
                    in_skip = False
                    for (s_start, s_end) in skip_ranges:
                        if s_start <= event_mid <= s_end:
                            in_skip = True
                            break
                    if in_skip:
                        skipped += 1
                        continue

                    durations_by_type['all'].append(event['dur'])
                    cat = event.get('cat', '')
                    name = event.get('name', '')
                    if cat and name:
                        raw_key = f"raw::{cat}::{name}"
                        if raw_key not in durations_by_type:
                            durations_by_type[raw_key] = []
                        durations_by_type[raw_key].append(event['dur'])
                    for event_type, matcher in EVENT_MAPPINGS.items():
                        if matches_event(event, matcher):
                            durations_by_type[event_type].append(event['dur'])
                            # Capture bytes for memcpy events
                            if event_type.startswith('memcpy_'):
                                bytes_val = event.get('args', {}).get('bytes', 0)
                                bytes_key = f'bytes::{event_type}'
                                if bytes_key not in durations_by_type:
                                    durations_by_type[bytes_key] = []
                                durations_by_type[bytes_key].append(bytes_val)
                            break

                skipped_list = sorted(skip_steps)
                print(f"    Step filtering: skipped steps {skipped_list}, "
                      f"removed {skipped} events")
            else:
                # No step info found, process all events
                for event in all_events:
                    durations_by_type['all'].append(event['dur'])
                    cat = event.get('cat', '')
                    name = event.get('name', '')
                    if cat and name:
                        raw_key = f"raw::{cat}::{name}"
                        if raw_key not in durations_by_type:
                            durations_by_type[raw_key] = []
                        durations_by_type[raw_key].append(event['dur'])
                    for event_type, matcher in EVENT_MAPPINGS.items():
                        if matches_event(event, matcher):
                            durations_by_type[event_type].append(event['dur'])
                            if event_type.startswith('memcpy_'):
                                bytes_val = event.get('args', {}).get('bytes', 0)
                                bytes_key = f'bytes::{event_type}'
                                if bytes_key not in durations_by_type:
                                    durations_by_type[bytes_key] = []
                                durations_by_type[bytes_key].append(bytes_val)
                            break
        else:
            with open_func(filepath, mode) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        event = json.loads(line)

                        # Collect all durations for total time
                        if 'dur' in event:
                            durations_by_type['all'].append(event['dur'])

                            # Store raw (cat, name) event for full-granularity analysis
                            cat = event.get('cat', '')
                            name = event.get('name', '')
                            if cat and name:
                                raw_key = f"raw::{cat}::{name}"
                                if raw_key not in durations_by_type:
                                    durations_by_type[raw_key] = []
                                durations_by_type[raw_key].append(event['dur'])

                            # Check each event type
                            for event_type, matcher in EVENT_MAPPINGS.items():
                                if matches_event(event, matcher):
                                    durations_by_type[event_type].append(event['dur'])
                                    if event_type.startswith('memcpy_'):
                                        bytes_val = event.get('args', {}).get('bytes', 0)
                                        bytes_key = f'bytes::{event_type}'
                                        if bytes_key not in durations_by_type:
                                            durations_by_type[bytes_key] = []
                                        durations_by_type[bytes_key].append(bytes_val)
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

    return durations_by_type


def read_pfw_folder(folder_path: str, use_dask: bool = True, num_workers: Optional[int] = None, skip_first_last_step: bool = True, warmup_steps: int = 3) -> Dict[str, List[float]]:
    """
    Read all PFW files from a folder and aggregate durations based on EVENT_MAPPINGS configuration.
    Uses Dask for parallel processing when available.

    Args:
        folder_path: Path to folder containing .pfw or .pfw.gz files
        use_dask: Whether to use Dask for parallel processing (default: True)
        num_workers: Number of parallel workers to use (default: None = use all CPU cores)
        skip_first_last_step: If True, exclude events from warmup and last steps
        warmup_steps: Number of initial steps to skip (default: 3)

    Returns:
        Dictionary mapping event types to duration lists (includes 'all' for all event durations)
    """
    # Find all .pfw and .pfw.gz files
    pfw_files = glob.glob(os.path.join(folder_path, '*.pfw'))
    pfw_gz_files = glob.glob(os.path.join(folder_path, '*.pfw.gz'))
    all_files = sorted(pfw_files + pfw_gz_files)

    if not all_files:
        print(f"Error: No .pfw or .pfw.gz files found in '{folder_path}'")
        sys.exit(1)

    print(f"  Found {len(all_files)} PFW files in '{os.path.basename(folder_path)}'")

    # Use Dask for parallel processing if available and enabled
    if DASK_AVAILABLE and use_dask and len(all_files) > 1:
        # Determine number of workers
        if num_workers is None:
            num_workers = multiprocessing.cpu_count()

        print(f"  Processing {len(all_files)} files in parallel using Dask ({num_workers} workers)...")

        # Create delayed tasks for each file
        delayed_tasks = [delayed(read_pfw_file)(filepath, skip_first_last_step=skip_first_last_step, warmup_steps=warmup_steps) for filepath in all_files]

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

            print(f"  Dask cluster started: {cluster}")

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
        aggregated_durations = {event_type: [] for event_type in get_event_types()}
        aggregated_durations['all'] = []

        for durations_dict in results:
            for event_type in list(durations_dict.keys()):
                if event_type not in aggregated_durations:
                    aggregated_durations[event_type] = []
                aggregated_durations[event_type].extend(durations_dict[event_type])
    else:
        # Sequential processing (fallback)
        if not DASK_AVAILABLE and use_dask:
            print(f"  Processing files sequentially (Dask not available)...")
        else:
            print(f"  Processing files sequentially...")

        aggregated_durations = {event_type: [] for event_type in get_event_types()}
        aggregated_durations['all'] = []

        for filepath in all_files:
            durations_dict = read_pfw_file(filepath, skip_first_last_step=skip_first_last_step, warmup_steps=warmup_steps)
            for event_type in list(durations_dict.keys()):
                if event_type not in aggregated_durations:
                    aggregated_durations[event_type] = []
                aggregated_durations[event_type].extend(durations_dict[event_type])

    # Print summary
    summary_parts = [f"{len(aggregated_durations[et])} {get_display_name(et)}" for et in get_event_types()]
    raw_event_count = sum(1 for k in aggregated_durations if k.startswith('raw::'))
    summary_parts.append(f"{len(aggregated_durations['all'])} total events")
    summary_parts.append(f"{raw_event_count} unique event types")
    print(f"  Total: {', '.join(summary_parts)}")

    return aggregated_durations


def calculate_statistics(data: np.ndarray) -> Dict:
    """Calculate descriptive statistics for data."""
    return {
        'count': len(data),
        'mean': np.mean(data),
        'median': np.median(data),
        'std': np.std(data, ddof=1),
        'min': np.min(data),
        'max': np.max(data),
        'q25': np.percentile(data, 25),
        'q75': np.percentile(data, 75),
        'sum': np.sum(data),
        'cv': np.std(data, ddof=1) / np.mean(data) if np.mean(data) > 0 else 0  # Coefficient of variation
    }


def fit_distributions(data: np.ndarray) -> Dict[str, Tuple[Dict, float]]:
    """Fit all distribution types and return parameters with goodness-of-fit."""
    results = {}
    
    # Normal
    mean = np.mean(data)
    stdev = np.std(data, ddof=1)
    _, p_val = stats.kstest(data, lambda x: stats.norm.cdf(x, mean, stdev))
    results['normal'] = ({'mean': float(mean), 'stdev': float(stdev), 'type': 'normal'}, p_val)
    
    # Uniform
    min_val = float(np.min(data))
    max_val = float(np.max(data))
    _, p_val = stats.kstest(data, lambda x: stats.uniform.cdf(x, min_val, max_val - min_val))
    results['uniform'] = ({'min': min_val, 'max': max_val, 'type': 'uniform'}, p_val)
    
    # Gamma (for positive data)
    data_positive = data[data > 0]
    if len(data_positive) > 0:
        mean_pos = np.mean(data_positive)
        var_pos = np.var(data_positive, ddof=1)
        scale = var_pos / mean_pos if mean_pos > 0 else 1.0
        shape = mean_pos / scale if scale > 0 else 1.0
        shape = max(shape, 0.01)
        scale = max(scale, 0.01)
        _, p_val = stats.kstest(data_positive, lambda x: stats.gamma.cdf(x, shape, scale=scale))
        results['gamma'] = ({'shape': float(shape), 'scale': float(scale), 'type': 'gamma'}, p_val)
    
    # Exponential
    if len(data_positive) > 0:
        scale = float(np.mean(data_positive))
        _, p_val = stats.kstest(data_positive, lambda x: stats.expon.cdf(x, scale=scale))
        results['exponential'] = ({'scale': scale, 'type': 'exponential'}, p_val)
    
    # Poisson
    lam = float(np.mean(data))
    data_int = np.round(data).astype(int)
    _, p_val = stats.kstest(data_int, lambda x: stats.poisson.cdf(x, lam))
    results['poisson'] = ({'lam': lam, 'type': 'poisson'}, p_val)
    
    return results


def plot_distribution_fit(data: np.ndarray, name: str, output_dir: str, event_type: str = "compute"):
    """
    Plot histogram with fitted distribution overlays for a single dataset.

    Args:
        data: Array of duration values
        name: Name of the input (for title)
        output_dir: Directory to save the plot
        event_type: Type of event (e.g., "compute", "getitem", "loopyield")
    """
    if len(data) == 0:
        print(f"  Skipping {event_type} plot for {name} (no data)")
        return

    # Fit distributions
    dist_fits = fit_distributions(data)
    best_dist_name = max(dist_fits.items(), key=lambda x: x[1][1])[0]
    best_dist_params, best_p_val = dist_fits[best_dist_name]

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot histogram
    counts, bins, patches = ax.hist(data, bins=50, density=True, alpha=0.6,
                                      color='skyblue', edgecolor='black', label='Data')

    # Plot fitted distributions
    x_range = np.linspace(data.min(), data.max(), 500)
    colors = ['red', 'green', 'orange', 'purple', 'brown']

    for i, (dist_name, (params, p_val)) in enumerate(dist_fits.items()):
        try:
            if dist_name == 'normal':
                y = stats.norm.pdf(x_range, params['mean'], params['stdev'])
                label = f"Normal (p={p_val:.4f})"
            elif dist_name == 'uniform':
                y = stats.uniform.pdf(x_range, params['min'], params['max'] - params['min'])
                label = f"Uniform (p={p_val:.4f})"
            elif dist_name == 'gamma':
                y = stats.gamma.pdf(x_range, params['shape'], scale=params['scale'])
                label = f"Gamma (p={p_val:.4f})"
            elif dist_name == 'exponential':
                y = stats.expon.pdf(x_range, scale=params['scale'])
                label = f"Exponential (p={p_val:.4f})"
            elif dist_name == 'poisson':
                # For Poisson, use bar plot on integer values
                x_int = np.arange(int(data.min()), int(data.max()) + 1)
                y_int = stats.poisson.pmf(x_int, params['lam'])
                ax.plot(x_int, y_int, 'o-', color=colors[i % len(colors)],
                       linewidth=2, markersize=3, alpha=0.7,
                       label=f"Poisson (p={p_val:.4f})")
                continue

            linestyle = '-' if dist_name == best_dist_name else '--'
            linewidth = 3 if dist_name == best_dist_name else 2
            ax.plot(x_range, y, linestyle=linestyle, color=colors[i % len(colors)],
                   linewidth=linewidth, alpha=0.8, label=label)
        except Exception as e:
            print(f"  Warning: Could not plot {dist_name} distribution: {e}")

    # Add statistics text box
    stats_text = f"Statistics:\n"
    stats_text += f"Mean: {np.mean(data):.2f} μs\n"
    stats_text += f"Median: {np.median(data):.2f} μs\n"
    stats_text += f"Std Dev: {np.std(data, ddof=1):.2f} μs\n"
    stats_text += f"Count: {len(data)}\n\n"
    stats_text += f"Best Fit: {best_dist_name.upper()}\n"
    stats_text += f"p-value: {best_p_val:.4f}"

    ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontsize=10, family='monospace')

    # Labels and formatting
    ax.set_xlabel('Duration (μs)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title(f'{name} - {event_type.capitalize()} Duration Distribution Fit',
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    # Save plot
    output_file = os.path.join(output_dir, f"{event_type}_distribution_fit.png")
    fig.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"  Distribution fit plot saved: {output_file}")


def compare_distributions(data1: np.ndarray, data2: np.ndarray, name: str) -> Dict:
    """
    Compare two distributions using various statistical tests.
    
    Returns similarity metrics and test results.
    """
    print(f"\n{'='*70}")
    print(f"Comparing: {name}")
    print(f"{'='*70}")
    
    # Basic statistics
    stats1 = calculate_statistics(data1)
    stats2 = calculate_statistics(data2)
    
    print(f"\nFile 1 Statistics:")
    print(f"  Count: {stats1['count']}")
    print(f"  Mean: {stats1['mean']:.2f} μs")
    print(f"  Median: {stats1['median']:.2f} μs")
    print(f"  Std Dev: {stats1['std']:.2f} μs")
    print(f"  Range: [{stats1['min']:.2f}, {stats1['max']:.2f}] μs")
    print(f"  IQR: [{stats1['q25']:.2f}, {stats1['q75']:.2f}] μs")
    print(f"  Total: {stats1['sum']:.2f} μs ({stats1['sum']/1000:.2f} ms)")
    print(f"  CV: {stats1['cv']:.4f}")
    
    print(f"\nFile 2 Statistics:")
    print(f"  Count: {stats2['count']}")
    print(f"  Mean: {stats2['mean']:.2f} μs")
    print(f"  Median: {stats2['median']:.2f} μs")
    print(f"  Std Dev: {stats2['std']:.2f} μs")
    print(f"  Range: [{stats2['min']:.2f}, {stats2['max']:.2f}] μs")
    print(f"  IQR: [{stats2['q25']:.2f}, {stats2['q75']:.2f}] μs")
    print(f"  Total: {stats2['sum']:.2f} μs ({stats2['sum']/1000:.2f} ms)")
    print(f"  CV: {stats2['cv']:.4f}")
    
    # Relative differences
    print(f"\nRelative Differences:")
    mean_diff = ((stats2['mean'] - stats1['mean']) / stats1['mean']) * 100
    median_diff = ((stats2['median'] - stats1['median']) / stats1['median']) * 100
    total_diff = ((stats2['sum'] - stats1['sum']) / stats1['sum']) * 100
    
    print(f"  Mean: {mean_diff:+.2f}%")
    print(f"  Median: {median_diff:+.2f}%")
    print(f"  Total Time: {total_diff:+.2f}%")
    
    # Statistical tests for similarity/dissimilarity
    print(f"\n{'Statistical Tests':-^70}")
    
    # 1. Two-sample Kolmogorov-Smirnov test
    ks_stat, ks_pval = stats.ks_2samp(data1, data2)
    print(f"\n1. Kolmogorov-Smirnov Test (Distribution Shape):")
    print(f"   Statistic: {ks_stat:.4f}")
    print(f"   p-value: {ks_pval:.4f}")
    if ks_pval < 0.05:
        print(f"   Result: DIFFERENT distributions (reject H0 at α=0.05)")
    else:
        print(f"   Result: SIMILAR distributions (fail to reject H0)")
    
    # 2. Mann-Whitney U test (for medians)
    u_stat, u_pval = stats.mannwhitneyu(data1, data2, alternative='two-sided')
    print(f"\n2. Mann-Whitney U Test (Central Tendency):")
    print(f"   Statistic: {u_stat:.4f}")
    print(f"   p-value: {u_pval:.4f}")
    if u_pval < 0.05:
        print(f"   Result: DIFFERENT medians (reject H0 at α=0.05)")
    else:
        print(f"   Result: SIMILAR medians (fail to reject H0)")
    
    # 3. Levene's test (for variance)
    levene_stat, levene_pval = stats.levene(data1, data2)
    print(f"\n3. Levene's Test (Variance Equality):")
    print(f"   Statistic: {levene_stat:.4f}")
    print(f"   p-value: {levene_pval:.4f}")
    if levene_pval < 0.05:
        print(f"   Result: DIFFERENT variances (reject H0 at α=0.05)")
    else:
        print(f"   Result: SIMILAR variances (fail to reject H0)")
    
    # 4. Effect size (Cohen's d for means)
    pooled_std = np.sqrt(((len(data1)-1)*stats1['std']**2 + (len(data2)-1)*stats2['std']**2) / (len(data1)+len(data2)-2))
    cohens_d = (stats2['mean'] - stats1['mean']) / pooled_std if pooled_std > 0 else 0
    print(f"\n4. Effect Size (Cohen's d):")
    print(f"   Value: {cohens_d:.4f}")
    if abs(cohens_d) < 0.2:
        effect_interpretation = "NEGLIGIBLE"
    elif abs(cohens_d) < 0.5:
        effect_interpretation = "SMALL"
    elif abs(cohens_d) < 0.8:
        effect_interpretation = "MEDIUM"
    else:
        effect_interpretation = "LARGE"
    print(f"   Interpretation: {effect_interpretation} difference")
    
    # 5. Wasserstein distance (Earth Mover's Distance)
    wasserstein = stats.wasserstein_distance(data1, data2)
    normalized_wasserstein = wasserstein / max(stats1['mean'], stats2['mean'])
    print(f"\n5. Wasserstein Distance (Distribution Similarity):")
    print(f"   Distance: {wasserstein:.2f} μs")
    print(f"   Normalized: {normalized_wasserstein:.4f}")
    if normalized_wasserstein < 0.1:
        print(f"   Interpretation: VERY SIMILAR distributions")
    elif normalized_wasserstein < 0.3:
        print(f"   Interpretation: MODERATELY SIMILAR distributions")
    else:
        print(f"   Interpretation: DISSIMILAR distributions")
    
    # Overall similarity score (0-100)
    # Based on multiple factors
    similarity_factors = []
    
    # KS test contribution (0-25 points)
    similarity_factors.append(min(ks_pval * 25, 25))
    
    # Mann-Whitney contribution (0-25 points)
    similarity_factors.append(min(u_pval * 25, 25))
    
    # Levene contribution (0-25 points)
    similarity_factors.append(min(levene_pval * 25, 25))
    
    # Effect size contribution (0-25 points)
    effect_score = max(0, 25 - abs(cohens_d) * 15)
    similarity_factors.append(effect_score)
    
    overall_similarity = sum(similarity_factors)
    
    print(f"\n{'='*70}")
    print(f"OVERALL SIMILARITY SCORE: {overall_similarity:.1f}/100")
    print(f"{'='*70}")
    
    if overall_similarity >= 80:
        conclusion = "HIGHLY SIMILAR"
    elif overall_similarity >= 60:
        conclusion = "MODERATELY SIMILAR"
    elif overall_similarity >= 40:
        conclusion = "SOMEWHAT DIFFERENT"
    else:
        conclusion = "VERY DIFFERENT"
    
    print(f"Conclusion: The distributions are {conclusion}")
    
    # Best fit distributions
    print(f"\n{'Distribution Fitting':-^70}")
    
    dist1 = fit_distributions(data1)
    dist2 = fit_distributions(data2)
    
    best1 = max(dist1.items(), key=lambda x: x[1][1])
    best2 = max(dist2.items(), key=lambda x: x[1][1])
    
    print(f"\nFile 1 Best Fit: {best1[0].upper()} (p-value: {best1[1][1]:.4f})")
    print(f"File 2 Best Fit: {best2[0].upper()} (p-value: {best2[1][1]:.4f})")
    
    if best1[0] == best2[0]:
        print(f"✓ Both files fit the same distribution type ({best1[0]})")
    else:
        print(f"✗ Files fit different distribution types ({best1[0]} vs {best2[0]})")
    
    return {
        'stats1': stats1,
        'stats2': stats2,
        'ks_stat': ks_stat,
        'ks_pval': ks_pval,
        'u_pval': u_pval,
        'levene_pval': levene_pval,
        'cohens_d': cohens_d,
        'wasserstein': wasserstein,
        'similarity_score': overall_similarity,
        'conclusion': conclusion,
        'best_dist1': best1[0],
        'best_dist2': best2[0]
    }


def format_yaml_config(params: Dict, file_label: str) -> str:
    """Format distribution parameters as YAML."""
    yaml_lines = [f"# {file_label}", "computation_time:"]

    for key, value in params.items():
        if key == 'type':
            yaml_lines.append(f"  {key}: {value}")
        else:
            if isinstance(value, float):
                yaml_lines.append(f"  {key}: {value:.6g}")
            else:
                yaml_lines.append(f"  {key}: {value}")

    return '\n'.join(yaml_lines)


def create_boxplots(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str = "comparison", disable_ylim: bool = False):
    """
    Create separate box plots for all event types across multiple inputs.
    Each category gets its own plot file.

    Args:
        data_dict: Dictionary mapping input names to dictionaries of event_type -> duration lists
        output_prefix: Prefix for output file names
    """
    # Create plots directory with output_prefix subdirectory if it doesn't exist
    plots_dir = os.path.join("plots", output_prefix)
    os.makedirs(plots_dir, exist_ok=True)
    
    input_names = list(data_dict.keys())
    
    # Color scheme
    colors = plt.cm.Set3(np.linspace(0, 1, len(input_names)))

    # Helper function to create a single boxplot
    def create_single_boxplot(data_list, labels, title, output_filename, plot_colors):
        """Create a single boxplot for one event category."""
        if not labels:
            print(f"  Skipping {output_filename} (no data)")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        bp = ax.boxplot(data_list, labels=labels, patch_artist=True,
                        notch=True, showmeans=True, meanline=True, whis=[5, 95])

        for patch, color in zip(bp['boxes'], plot_colors[:len(data_list)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Calculate y-axis limits to ensure 5th-95th percentile uses 80% of y-axis
        if not disable_ylim:
            all_data = np.concatenate(data_list)
            p5 = np.percentile(all_data, 5)
            p95 = np.percentile(all_data, 95)
            percentile_range = p95 - p5
            y_margin = percentile_range * 0.125
            y_min = max(0, p5 - y_margin)
            y_max = p95 + y_margin
            ax.set_ylim(y_min, y_max)

        ax.set_xlabel('Data Loader Configuration', fontsize=12)
        ax.set_ylabel('Duration (μs)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.tick_params(axis='x', rotation=0, labelsize=9)

        plt.tight_layout()
        output_path = os.path.join(plots_dir, output_filename)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {output_path}")

    # Create boxplots for each event type dynamically
    for event_type in get_event_types():
        # Filter data for this event type
        event_data_filtered = []
        event_labels = []
        for i, name in enumerate(input_names):
            event_durations = data_dict[name].get(event_type, [])
            if len(event_durations) > 0:
                event_data_filtered.append(np.array(event_durations))
                event_labels.append(get_run_label(name))

        if event_data_filtered:
            display_name = get_display_name(event_type)
            filename_suffix = "_nylim" if disable_ylim else ""
            create_single_boxplot(event_data_filtered, event_labels,
                                 f'{display_name} Duration Distribution',
                                 f'{event_type}_boxplot{filename_suffix}.png', colors)

    print(f"\nBox plots saved to: {plots_dir}")

    # Helper function to create a single violin plot
    def create_single_violinplot(data_list, labels, title, output_filename, plot_colors):
        """Create a single violin plot for one event category."""
        if not labels:
            print(f"  Skipping {output_filename} (no data)")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        parts = ax.violinplot(data_list, positions=range(len(labels)),
                             showmeans=True, showmedians=True, showextrema=True)

        for pc, color in zip(parts['bodies'], plot_colors[:len(data_list)]):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

        # Calculate y-axis limits to ensure 5th-95th percentile uses 80% of y-axis
        if not disable_ylim:
            all_data = np.concatenate(data_list)
            p5 = np.percentile(all_data, 5)
            p95 = np.percentile(all_data, 95)
            percentile_range = p95 - p5
            y_margin = percentile_range * 0.125
            y_min = max(0, p5 - y_margin)
            y_max = p95 + y_margin
            ax.set_ylim(y_min, y_max)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=0, ha='center', fontsize=9)
        ax.set_xlabel('Data Loader Configuration', fontsize=12)
        ax.set_ylabel('Duration (μs)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        output_path = os.path.join(plots_dir, output_filename)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {output_path}")

    # Create violin plots for each event type dynamically
    for event_type in get_event_types():
        # Filter data for this event type
        event_data_filtered = []
        event_labels = []
        for i, name in enumerate(input_names):
            event_durations = data_dict[name].get(event_type, [])
            if len(event_durations) > 0:
                event_data_filtered.append(np.array(event_durations))
                event_labels.append(get_run_label(name))
        
        if event_data_filtered:
            display_name = get_display_name(event_type)
            filename_suffix = "_nylim" if disable_ylim else ""
            create_single_violinplot(event_data_filtered, event_labels,
                                    f'{display_name} Distribution (Violin Plot)', 
                                    f'{event_type}_violinplot{filename_suffix}.png', colors)

    print(f"Violin plots saved to: {plots_dir}")

    # Create summary statistics table plot
    create_summary_table(data_dict, output_prefix)


def create_distribution_line_plots(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str):
    """
    Create separate line plots showing the probability density/distribution curves for comparison.
    Each category gets its own plot file.

    Args:
        data_dict: Dictionary mapping input names to dictionaries of event_type -> duration lists
        output_prefix: Prefix for output file names
    """
    # Create plots directory with output_prefix subdirectory if it doesn't exist
    plots_dir = os.path.join("plots", output_prefix)
    os.makedirs(plots_dir, exist_ok=True)

    input_names = list(data_dict.keys())

    # Color scheme
    colors = cm.get_cmap('tab10')(np.linspace(0, 1, len(input_names)))

    # Helper function to create a single distribution line plot
    def create_single_distribution_plot(data_filtered, title, output_filename):
        """Create a single distribution line plot for one event category."""
        if not data_filtered:
            print(f"  Skipping {output_filename} (no data)")
            return

        fig, ax = plt.subplots(figsize=(10, 6))

        for name, data in data_filtered.items():
            color_idx = list(input_names).index(name)

            # Calculate histogram for distribution
            counts, bins = np.histogram(data, bins=50, density=True)
            bin_centers = (bins[:-1] + bins[1:]) / 2

            # Plot as line
            ax.plot(bin_centers, counts, label=get_run_label(name).replace('\n', ' '), linewidth=2, color=colors[color_idx])

        ax.set_xlabel('Duration (μs)', fontsize=12)
        ax.set_ylabel('Probability Density', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(axis='both', alpha=0.3, linestyle='--')

        plt.tight_layout()
        output_path = os.path.join(plots_dir, output_filename)
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {output_path}")

    # Create distribution line plots for each event type dynamically
    for event_type in get_event_types():
        # Filter data for this event type
        event_data_filtered = {}
        for name in input_names:
            event_durations = data_dict[name].get(event_type, [])
            if len(event_durations) > 0:
                event_data_filtered[name] = np.array(event_durations)
        
        if event_data_filtered:
            display_name = get_display_name(event_type)
            create_single_distribution_plot(event_data_filtered,
                                           f'{display_name} Duration Distribution Comparison',
                                           f'{event_type}_distribution.png')

    print(f"Distribution line plots saved to: {plots_dir}")


def save_duration_csvs(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str):
    """Save duration data as CSV files for each input."""
    # Create plots directory with output_prefix subdirectory if it doesn't exist
    plots_dir = os.path.join("plots", output_prefix)
    os.makedirs(plots_dir, exist_ok=True)

    import csv

    for input_name, event_data in data_dict.items():
        # Create CSV for this input
        csv_filename = f"{input_name}_durations.csv"
        csv_path = os.path.join(plots_dir, csv_filename)

        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['event_type', 'duration'])

            # Write durations for each event type dynamically
            for event_type in get_event_types():
                durations = event_data.get(event_type, [])
                for dur in durations:
                    writer.writerow([event_type, dur])

        print(f"  Saved: {csv_path}")

    print(f"\nAll duration CSVs saved to: {plots_dir}")


def create_summary_table(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str):
    """Create a summary statistics table as an image."""
    # Create plots directory with output_prefix subdirectory if it doesn't exist
    plots_dir = os.path.join("plots", output_prefix)
    os.makedirs(plots_dir, exist_ok=True)

    input_names = list(data_dict.keys())
    event_types = get_event_types()

    # Calculate statistics for each input
    stats_rows = []
    for name in input_names:
        row = [name]
        for event_type in event_types:
            event_data = np.array(data_dict[name].get(event_type, []))
            row.extend([
                f"{len(event_data)}",
                f"{np.mean(event_data):.1f}" if len(event_data) > 0 else "N/A",
                f"{np.median(event_data):.1f}" if len(event_data) > 0 else "N/A",
                f"{np.sum(event_data)/1000:.1f}" if len(event_data) > 0 else "N/A"
            ])
        stats_rows.append(row)

    # Create column labels dynamically
    col_labels = ['Input']
    for event_type in event_types:
        display_name = get_display_name(event_type)
        col_labels.extend([
            f'{display_name}\\nCount',
            f'{display_name}\\nMean (μs)',
            f'{display_name}\\nMedian (μs)',
            f'{display_name}\\nTotal (ms)'
        ])

    output_file = os.path.join(plots_dir, "summary.txt")
    header_labels = [label.replace("\n", " ") for label in col_labels]
    with open(output_file, "w", encoding="utf-8") as file_handle:
        file_handle.write("\t".join(header_labels) + "\n")
        for row in stats_rows:
            file_handle.write("\t".join(row) + "\n")

    print(f"Summary stats saved to: {output_file}")


def create_cuda_transfer_summary(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str):
    """
    Create a CUDA memory transfer summary showing bytes transferred, bandwidth, and
    kernel statistics for each input.

    Args:
        data_dict: Dictionary mapping input names to dictionaries of event_type -> data lists
        output_prefix: Prefix for output file names
    """
    plots_dir = os.path.join("plots", output_prefix)
    os.makedirs(plots_dir, exist_ok=True)

    memcpy_types = ['memcpy_htod', 'memcpy_dtoh', 'memcpy_dtod']
    input_names = list(data_dict.keys())

    # Check if any input has CUDA data
    has_cuda = False
    for name in input_names:
        for mt in memcpy_types:
            if len(data_dict[name].get(mt, [])) > 0:
                has_cuda = True
                break
        if data_dict[name].get('cuda_kernel', []):
            has_cuda = True
        if has_cuda:
            break

    if not has_cuda:
        return

    lines = []
    lines.append("=" * 80)
    lines.append("CUDA MEMORY TRANSFER & KERNEL SUMMARY")
    lines.append("=" * 80)

    for name in input_names:
        lines.append(f"\n{'─' * 60}")
        lines.append(f"  {name}")
        lines.append(f"{'─' * 60}")

        # Memory transfer summary
        lines.append("\n  Memory Transfers:")
        total_bytes_all = 0
        total_dur_all = 0
        for mt in memcpy_types:
            durations = data_dict[name].get(mt, [])
            bytes_data = data_dict[name].get(f'bytes::{mt}', [])
            if not durations:
                continue
            count = len(durations)
            dur_arr = np.array(durations)
            total_dur = np.sum(dur_arr)
            total_dur_all += total_dur

            if bytes_data:
                bytes_arr = np.array(bytes_data)
                total_bytes = np.sum(bytes_arr)
                total_bytes_all += total_bytes
                mean_bytes = np.mean(bytes_arr)
                # Bandwidth: total_bytes / total_dur (dur is in μs)
                bw_MBps = (total_bytes / 1e6) / (total_dur / 1e6) if total_dur > 0 else 0

                lines.append(f"    {get_display_name(mt)}:")
                lines.append(f"      Count: {count}")
                lines.append(f"      Total bytes: {total_bytes / 1e6:.2f} MB")
                lines.append(f"      Mean size: {mean_bytes / 1e3:.2f} KB")
                lines.append(f"      Total time: {total_dur / 1e3:.2f} ms")
                lines.append(f"      Mean time: {np.mean(dur_arr):.2f} μs")
                lines.append(f"      Bandwidth: {bw_MBps:.2f} MB/s")
            else:
                lines.append(f"    {get_display_name(mt)}:")
                lines.append(f"      Count: {count}")
                lines.append(f"      Total time: {total_dur / 1e3:.2f} ms")
                lines.append(f"      Mean time: {np.mean(dur_arr):.2f} μs")

        if total_bytes_all > 0:
            lines.append(f"\n    Total transfer volume: {total_bytes_all / 1e6:.2f} MB")
            if total_dur_all > 0:
                lines.append(f"    Total transfer time: {total_dur_all / 1e3:.2f} ms")
                overall_bw = (total_bytes_all / 1e6) / (total_dur_all / 1e6)
                lines.append(f"    Overall transfer bandwidth: {overall_bw:.2f} MB/s")

        # CUDA kernel summary
        kernel_durations = data_dict[name].get('cuda_kernel', [])
        if kernel_durations:
            kern_arr = np.array(kernel_durations)
            lines.append(f"\n  CUDA Kernels:")
            lines.append(f"    Count: {len(kern_arr)}")
            lines.append(f"    Total time: {np.sum(kern_arr) / 1e3:.2f} ms")
            lines.append(f"    Mean duration: {np.mean(kern_arr):.2f} μs")
            lines.append(f"    Median duration: {np.median(kern_arr):.2f} μs")
            lines.append(f"    Min: {np.min(kern_arr):.2f} μs, Max: {np.max(kern_arr):.2f} μs")

        # CUDA runtime summary
        runtime_durations = data_dict[name].get('cuda_runtime', [])
        if runtime_durations:
            rt_arr = np.array(runtime_durations)
            lines.append(f"\n  CUDA Runtime API Calls:")
            lines.append(f"    Count: {len(rt_arr)}")
            lines.append(f"    Total time: {np.sum(rt_arr) / 1e3:.2f} ms")
            lines.append(f"    Mean duration: {np.mean(rt_arr):.2f} μs")

    summary_text = "\n".join(lines)
    print(summary_text)

    # Save to file
    output_file = os.path.join(plots_dir, "cuda_transfer_summary.txt")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")
    print(f"\nCUDA transfer summary saved to: {output_file}")

    # Create byte transfer comparison boxplots
    _create_transfer_size_plots(data_dict, output_prefix)


def _create_transfer_size_plots(data_dict: Dict[str, Dict[str, List[float]]], output_prefix: str):
    """Create boxplots comparing memory transfer sizes (bytes) across inputs."""
    plots_dir = os.path.join("plots", output_prefix)
    input_names = list(data_dict.keys())
    colors = plt.cm.Set3(np.linspace(0, 1, len(input_names)))

    memcpy_types = ['memcpy_htod', 'memcpy_dtoh', 'memcpy_dtod']

    for mt in memcpy_types:
        data_list = []
        labels = []
        for name in input_names:
            bytes_data = data_dict[name].get(f'bytes::{mt}', [])
            if bytes_data:
                # Convert to KB for readability
                data_list.append(np.array(bytes_data) / 1024.0)
                labels.append(get_run_label(name))

        if not data_list:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        bp = ax.boxplot(data_list, labels=labels, patch_artist=True,
                        notch=True, showmeans=True, meanline=True, whis=[5, 95])

        for patch, color in zip(bp['boxes'], colors[:len(data_list)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_xlabel('Input', fontsize=12)
        ax.set_ylabel('Transfer Size (KB)', fontsize=12)
        ax.set_title(f'{get_display_name(mt)} - Transfer Size Distribution', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        output_path = os.path.join(plots_dir, f'{mt}_bytes_boxplot.png')
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Compare getitem time distributions between multiple PFW files/folders',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two folders with prefix "exp1"
  %(prog)s exp1 folder1/ folder2/

  # Compare three or more folders
  %(prog)s my_comparison folder1/ folder2/ folder3/ folder4/

  # Compare files and folders
  %(prog)s test1 file1.pfw.gz folder2/ file3.pfw

  # Disable parallel processing
  %(prog)s exp1 folder1/ folder2/ --no-dask

  # Specify number of workers
  %(prog)s exp1 folder1/ folder2/ -j 8
        """
    )
    parser.add_argument('prefix', help='Prefix name for output plots (e.g., "exp1", "baseline")')
    parser.add_argument('inputs', nargs='+', help='PFW files or folders to compare (provide 2 or more)')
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
    parser.add_argument(
        '--no-ylim',
        action='store_true',
        help='Disable automatic y-axis limits (use matplotlib default auto-scaling instead of 5th-95th percentile)'
    )
    parser.add_argument(
        '-ox', '--remove-outliers',
        action='store_true',
        help='Remove extreme upper outliers (>3x median) to prevent plot skewing'
    )

    args = parser.parse_args()

    if len(args.inputs) < 2:
        print("Error: Please provide at least 2 inputs to compare.")
        sys.exit(1)

    print("="*70)
    print("PFW Distribution Comparator")
    print("="*70)
    print(f"\nComparing {len(args.inputs)} inputs\n")

    # Store data and track outliers
    data_dict = {}
    all_getitem_data = []
    all_total_data = []
    outlier_stats = {}  # Track removed outliers per input

    for input_path in args.inputs:
        print(f"\nProcessing: {input_path}")
        
        # Try to load from cache first
        durations_dict = load_cache(input_path, args.prefix)
        
        if durations_dict is None:
            # Cache miss or outdated - read from PFW files
            if os.path.isdir(input_path):
                durations_dict = read_pfw_folder(
                    input_path,
                    use_dask=not args.no_dask,
                    num_workers=args.workers
                )
                input_name = os.path.basename(input_path.rstrip('/'))
            elif os.path.isfile(input_path):
                durations_dict = read_pfw_file(input_path)
                input_name = os.path.basename(input_path)
            else:
                print(f"Error: '{input_path}' is not a valid file or folder.")
                sys.exit(1)
            
            # Save to cache for future runs
            save_cache(input_path, durations_dict, args.prefix)
        else:
            # Cache hit - determine input name
            if os.path.isdir(input_path):
                input_name = os.path.basename(input_path.rstrip('/'))
            else:
                input_name = os.path.basename(input_path)

        # Extract specific event types and optionally remove upper outliers
        event_data = {}
        outlier_stats[input_name] = {}
        
        for event_type in get_event_types():
            original_data = durations_dict[event_type]
            
            if args.remove_outliers:
                filtered_data, num_removed, removed_values = remove_upper_outliers(original_data)
                event_data[event_type] = filtered_data
                
                if num_removed > 0:
                    outlier_stats[input_name][event_type] = {
                        'count': num_removed,
                        'values': removed_values,
                        'original_count': len(original_data)
                    }
                    print(f"  {get_display_name(event_type)}: Removed {num_removed} upper outliers (>{np.median(original_data) * 3.0:.0f} μs)")
            else:
                event_data[event_type] = original_data
        
        # Don't filter 'all' events - keep complete data
        event_data['all'] = durations_dict['all']

        # Carry over bytes:: data for memcpy transfer size analysis
        for key in durations_dict:
            if key.startswith('bytes::'):
                event_data[key] = durations_dict[key]

        # Check if there's any data at all
        has_data = any(len(event_data[et]) > 0 for et in get_event_types()) or len(event_data['all']) > 0
        if not has_data:
            print(f"Warning: No events found in '{input_path}'. Skipping.")
            continue

        data_dict[input_name] = event_data
        all_getitem_data.append(event_data.get('getitem', []))
        all_total_data.append(event_data['all'])

    if len(data_dict) < 2:
        print("\nError: At least 2 inputs with valid events are required.")
        sys.exit(1)

    # Generate individual distribution fit plots for each folder
    print(f"\n{'='*70}")
    print("GENERATING INDIVIDUAL DISTRIBUTION FITS")
    print(f"{'='*70}")

    plots_base_dir = os.path.join("plots", args.prefix)
    os.makedirs(plots_base_dir, exist_ok=True)

    for name, event_data in data_dict.items():
        print(f"\nGenerating distribution fits for: {name}")

        # Create subdirectory for this input
        input_plots_dir = os.path.join(plots_base_dir, name)
        os.makedirs(input_plots_dir, exist_ok=True)

        # Plot distribution for each event type dynamically
        for event_type in get_event_types():
            durations = event_data.get(event_type, [])
            if durations and len(durations) > 0:
                plot_distribution_fit(np.array(durations), name, input_plots_dir, event_type)

    # Save duration data as CSV files
    print(f"\n{'='*70}")
    print("SAVING DURATION DATA AS CSV")
    print(f"{'='*70}")
    save_duration_csvs(data_dict, args.prefix)

    # Generate box plots and summary visualizations
    print(f"\n{'='*70}")
    print("GENERATING COMPARISON VISUALIZATIONS")
    print(f"{'='*70}")
    create_boxplots(data_dict, args.prefix, disable_ylim=args.no_ylim)
    create_distribution_line_plots(data_dict, args.prefix)

    # CUDA memory transfer and kernel summary
    create_cuda_transfer_summary(data_dict, args.prefix)

    # Perform pairwise comparisons if exactly 2 inputs
    if len(data_dict) == 2:
        print(f"\n{'='*70}")
        print("PAIRWISE COMPARISON (2 inputs detected)")
        print(f"{'='*70}")

        input_names = list(data_dict.keys())
        # Get event data for both inputs
        event_data1 = data_dict[input_names[0]]
        event_data2 = data_dict[input_names[1]]

        # Extract specific event types for comparison
        getitem1 = event_data1.get('getitem', [])
        getitem2 = event_data2.get('getitem', [])
        compute1 = event_data1.get('compute', [])
        compute2 = event_data2.get('compute', [])
        all1 = event_data1.get('all', [])
        all2 = event_data2.get('all', [])

        # Compare getitem distributions if both have data
        if getitem1 and getitem2:
            getitem_results = compare_distributions(
                np.array(getitem1),
                np.array(getitem2),
                "__getitem__ Duration Distribution"
            )
        else:
            getitem_results = None

        # Compare compute distributions if both have data
        if compute1 and compute2:
            compute_results = compare_distributions(
                np.array(compute1),
                np.array(compute2),
                "TorchFramework.compute Duration Distribution"
            )
        else:
            compute_results = None

        # Compare total time distributions
        total_results = compare_distributions(
            np.array(all1),
            np.array(all2),
            "Total Time Distribution (All Events)"
        )

        # Summary
        print(f"\n\n{'='*70}")
        print("SUMMARY")
        print(f"{'='*70}")

        if getitem_results:
            print(f"\n__getitem__ Times:")
            print(f"  Similarity: {getitem_results['similarity_score']:.1f}/100 ({getitem_results['conclusion']})")
            print(f"  {input_names[0]} Total: {getitem_results['stats1']['sum']/1000:.2f} ms")
            print(f"  {input_names[1]} Total: {getitem_results['stats2']['sum']/1000:.2f} ms")
            print(f"  Difference: {((getitem_results['stats2']['sum'] - getitem_results['stats1']['sum'])/getitem_results['stats1']['sum']*100):+.2f}%")

        if compute_results:
            print(f"\nTorchFramework.compute Times:")
            print(f"  Similarity: {compute_results['similarity_score']:.1f}/100 ({compute_results['conclusion']})")
            print(f"  {input_names[0]} Total: {compute_results['stats1']['sum']/1000:.2f} ms")
            print(f"  {input_names[1]} Total: {compute_results['stats2']['sum']/1000:.2f} ms")
            print(f"  Difference: {((compute_results['stats2']['sum'] - compute_results['stats1']['sum'])/compute_results['stats1']['sum']*100):+.2f}%")

        print(f"\nTotal Times (All Events):")
        print(f"  Similarity: {total_results['similarity_score']:.1f}/100 ({total_results['conclusion']})")
        print(f"  {input_names[0]} Total: {total_results['stats1']['sum']/1000:.2f} ms")
        print(f"  {input_names[1]} Total: {total_results['stats2']['sum']/1000:.2f} ms")
        print(f"  Difference: {((total_results['stats2']['sum'] - total_results['stats1']['sum'])/total_results['stats1']['sum']*100):+.2f}%")

    else:
        # Multiple inputs - provide statistical overview
        print(f"\n{'='*70}")
        print(f"STATISTICAL OVERVIEW ({len(data_dict)} inputs)")
        print(f"{'='*70}")

        for name, event_data in data_dict.items():
            print(f"\n{name}:")
            # Print statistics for each event type
            for event_type in get_event_types():
                event_data_list = event_data.get(event_type, [])
                if len(event_data_list) > 0:
                    display_name = get_display_name(event_type)
                    print(f"  {display_name}:")
                    print(f"    Count: {len(event_data_list)}")
                    print(f"    Mean: {np.mean(event_data_list):.2f} μs")
                    print(f"    Median: {np.median(event_data_list):.2f} μs")
                    print(f"    Std Dev: {np.std(event_data_list, ddof=1):.2f} μs")
    
    # Print outlier removal summary
    if any(outlier_stats.values()):
        print(f"\n{'='*70}")
        print("OUTLIER REMOVAL SUMMARY")
        print(f"{'='*70}")
        print("Removed extreme upper outliers (>3x median) to prevent plot skewing:")
        for input_name, event_outliers in outlier_stats.items():
            if event_outliers:
                print(f"\n{input_name}:")
                for event_type, stats in event_outliers.items():
                    display_name = get_display_name(event_type)
                    pct = (stats['count'] / stats['original_count']) * 100
                    print(f"  {display_name}: {stats['count']} outliers removed ({pct:.1f}% of {stats['original_count']} events)")
                    if len(stats['values']) <= 5:
                        print(f"    Removed values: {[f'{v:.0f}' for v in stats['values']]}")
                    else:
                        print(f"    Removed values (first 5): {[f'{v:.0f}' for v in stats['values'][:5]]}")


    # YAML configurations for all inputs
    print(f"\n\n{'='*70}")
    print("RECOMMENDED YAML CONFIGURATIONS")
    print(f"{'='*70}")

    for name, event_data in data_dict.items():
        # Prefer compute data if available, otherwise use getitem
        compute_data = event_data.get('compute', [])
        getitem_data = event_data.get('getitem', [])
        if compute_data and len(compute_data) > 0:
            dist = fit_distributions(np.array(compute_data))
            best = max(dist.items(), key=lambda x: x[1][1])[1][0]
            print(f"\n{format_yaml_config(best, name + ' (TorchFramework.compute)')}")
        elif getitem_data and len(getitem_data) > 0:
            dist = fit_distributions(np.array(getitem_data))
            best = max(dist.items(), key=lambda x: x[1][1])[1][0]
            print(f"\n{format_yaml_config(best, name + ' (__getitem__)')}")


if __name__ == '__main__':
    main()