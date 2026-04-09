#!/usr/bin/env python3
"""
Compare pure training .pfw traces against DLIO .pfw traces.

Parses dftracer .pfw files to extract per-step compute durations.
- Pure training traces log: compute (category = model name)
- DLIO traces log: compute (cat="ai_framework", name="TorchFramework.compute")

Usage:
    python scripts/pure_comparison_plot.py \\
        --pure   resnet50_pure*.pfw \\
        --dlio   dlio_benchmark/hydra_log/resnet50/<run>/trace-0-of-1.pfw \\
        --output results/comparison

    # Multiple DLIO traces (e.g. data vs synthetic)
    python scripts/pure_comparison_plot.py \\
        --pure   resnet50_pure*.pfw \\
        --dlio   hydra_log/resnet50/run_data/trace-0-of-1.pfw \\
                 hydra_log/resnet50/run_synth/trace-0-of-1.pfw \\
        --dlio-labels "DLIO (data)" "DLIO (synthetic)" \\
        --output results/comparison
"""

import argparse
import gzip
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# -- PFW parsing -------------------------------------------------------------

# Events to extract from pure training traces
PURE_EVENTS = {"compute", "data_loading"}

# Events to extract from DLIO traces (no data_loading — DLIO __getitem__
# fires per-sample, not per-batch, so not directly comparable)
DLIO_EVENT_MAP = {
    ("ai_framework", "TorchFramework.compute"): "compute",
}


def parse_pfw(filepath, is_dlio=False):
    """Parse a .pfw trace file and extract per-step event durations.

    Returns:
        (data, overall_time_s) where:
        - data: dict mapping event_name -> list of durations in seconds
        - overall_time_s: wall time from first to last event (seconds)
    """
    open_fn = gzip.open if filepath.endswith(".gz") else open

    events_raw = defaultdict(list)

    with open_fn(filepath, "rt") as f:
        for line in f:
            line = line.strip().rstrip(",")
            if not line or line in ("[]", "[", "]"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            if ev.get("ph") != "X":
                continue

            cat = ev.get("cat", "")
            name = ev.get("name", "")
            dur = ev.get("dur", 0)
            ts = ev.get("ts", 0)

            if is_dlio:
                key = DLIO_EVENT_MAP.get((cat, name))
                if key:
                    events_raw[key].append((ts, dur))
            else:
                if name in PURE_EVENTS:
                    events_raw[name].append((ts, dur))

    result = {}
    overall_time_s = 0.0
    for event_name, entries in events_raw.items():
        entries.sort(key=lambda x: x[0])
        result[event_name] = [dur / 1e6 for _, dur in entries]

    # Overall time: first event start to last event end across all events
    all_entries = [e for entries in events_raw.values() for e in entries]
    if all_entries:
        first_start = min(ts for ts, _ in all_entries)
        last_end = max(ts + dur for ts, dur in all_entries)
        overall_time_s = (last_end - first_start) / 1e6

    return result, overall_time_s


def find_pfw_files(path):
    """Given a path, return list of .pfw files. Handles single file or directory."""
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = []
        for f in sorted(os.listdir(path)):
            if f.endswith(".pfw") or f.endswith(".pfw.gz"):
                files.append(os.path.join(path, f))
        return files
    return [path] if os.path.exists(path) else []


# -- Plotting ----------------------------------------------------------------

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def generate_plots(pure_data, pure_overall, dlio_datasets, output_dir):
    """Generate compute comparison plots."""
    os.makedirs(output_dir, exist_ok=True)

    datasets = []
    overall_times = {}
    if "compute" in pure_data:
        datasets.append({"label": "Pure Training", "times": pure_data["compute"]})
        overall_times["Pure Training"] = pure_overall
    for ds in dlio_datasets:
        if "compute" in ds["data"]:
            datasets.append({"label": ds["label"], "times": ds["data"]["compute"]})
            overall_times[ds["label"]] = ds["overall_time"]

    if not datasets:
        print("  No compute data to plot")
        return

    # ── Per-step bar chart ───────────────────────────────────────────────
    max_steps = max(len(d["times"]) for d in datasets)
    x = np.arange(1, max_steps + 1)
    n = len(datasets)
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, ds in enumerate(datasets):
        times = ds["times"]
        offset = (i - n / 2 + 0.5) * width
        ax.bar(x[:len(times)] + offset, times, width,
               label=ds["label"], color=COLORS[i % len(COLORS)], alpha=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Time (s)")
    ax.set_title("Compute Time - Per Step")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "compute_per_step.png"), dpi=150)
    plt.close(fig)

    step_info = ", ".join(f"{ds['label']}={len(ds['times'])} steps" for ds in datasets)
    print(f"  Per-step: {step_info}")

    # ── Comparison plots (only when >1 dataset) ─────────────────────────
    if len(datasets) > 1:
        # Summary bars: mean + total
        means = [np.mean(ds["times"]) for ds in datasets]
        totals = [np.sum(ds["times"]) for ds in datasets]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        ax = axes[0]
        x_pos = np.arange(2)
        for i, ds in enumerate(datasets):
            vals = [means[i], totals[i]]
            offset = (i - n / 2 + 0.5) * width
            bars = ax.bar(x_pos + offset, vals, width,
                          label=ds["label"], color=COLORS[i % len(COLORS)], alpha=0.8)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{val:.4f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Mean Step (s)", "Total (s)"])
        ax.set_title("Compute Summary")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        # Box plot distribution
        ax = axes[1]
        data = [ds["times"] for ds in datasets]
        labels = [ds["label"] for ds in datasets]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
        for i, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(COLORS[i % len(COLORS)])
            patch.set_alpha(0.6)
        ax.set_ylabel("Time (s)")
        ax.set_title("Compute Distribution")
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "compute_comparison.png"), dpi=150)
        plt.close(fig)

    # ── Data loading + compute stacked bar (pure training) ────────────────
    has_dl = "data_loading" in pure_data
    if has_dl and "compute" in pure_data:
        dl = pure_data["data_loading"]
        comp = pure_data["compute"]
        n_steps = min(len(dl), len(comp))
        steps = np.arange(1, n_steps + 1)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(steps, dl[:n_steps], color="#55A868", alpha=0.8, label="Data Loading")
        ax.bar(steps, comp[:n_steps], bottom=dl[:n_steps], color="#4C72B0",
               alpha=0.8, label="Compute")
        ax.set_xlabel("Step")
        ax.set_ylabel("Time (s)")
        ax.set_title("Pure Training - Data Loading + Compute Per Step")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "data_loading_breakdown.png"), dpi=150)
        plt.close(fig)

    # ── Text summary ─────────────────────────────────────────────────────
    print(f"\n{'=' * 100}")
    print("TIMING SUMMARY")
    print(f"{'=' * 100}")
    header = (f"{'Source':<25} {'Event':<15} {'Steps':>6} "
              f"{'Mean (s)':>10} {'Median (s)':>10} {'Total (s)':>10} {'Overall (s)':>12}")
    print(header)
    print("-" * len(header))

    for ds in datasets:
        t = ds["times"]
        ov = overall_times.get(ds["label"], 0.0)
        print(f"{ds['label']:<25} {'compute':<15} {len(t):>6} "
              f"{np.mean(t):>10.4f} {np.median(t):>10.4f} "
              f"{np.sum(t):>10.4f} {ov:>12.4f}")

    if has_dl:
        dl = pure_data["data_loading"]
        print(f"{'Pure Training':<25} {'data_loading':<15} {len(dl):>6} "
              f"{np.mean(dl):>10.4f} {np.median(dl):>10.4f} "
              f"{np.sum(dl):>10.4f} {'':<12}")


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare pure training vs DLIO pfw traces")
    parser.add_argument("--pure", nargs="+", required=True,
                        help="Pure training .pfw file(s) or directory")
    parser.add_argument("--dlio", nargs="*", default=[],
                        help="DLIO .pfw file(s) or directories")
    parser.add_argument("--dlio-labels", nargs="*", default=[],
                        help="Labels for each DLIO trace (default: DLIO-1, DLIO-2, ...)")
    parser.add_argument("--output", default="pure_comparison_plots",
                        help="Output directory for plots (default: pure_comparison_plots)")
    args = parser.parse_args()

    # -- Parse pure training traces --
    pure_files = []
    for p in args.pure:
        pure_files.extend(find_pfw_files(p))

    if not pure_files:
        print(f"Error: No .pfw files found for --pure: {args.pure}")
        sys.exit(1)

    print(f"Pure training traces: {pure_files}")
    pure_data = {}
    pure_overall = 0.0
    for pf in pure_files:
        data, overall = parse_pfw(pf, is_dlio=False)
        for k, v in data.items():
            pure_data.setdefault(k, []).extend(v)
        pure_overall = max(pure_overall, overall)

    if not pure_data:
        print("Error: No compute events found in pure traces")
        sys.exit(1)

    for k, v in pure_data.items():
        print(f"  Pure {k}: {len(v)} events, mean={np.mean(v):.4f}s, overall={pure_overall:.4f}s")

    # -- Parse DLIO traces --
    dlio_datasets = []
    for i, dlio_path in enumerate(args.dlio):
        dlio_files = find_pfw_files(dlio_path)
        if not dlio_files:
            print(f"Warning: No .pfw files found for DLIO path: {dlio_path}")
            continue

        label = args.dlio_labels[i] if i < len(args.dlio_labels) else f"DLIO-{i+1}"
        print(f"\nDLIO trace ({label}): {dlio_files}")

        dlio_data = {}
        dlio_overall = 0.0
        for df in dlio_files:
            data, overall = parse_pfw(df, is_dlio=True)
            for k, v in data.items():
                dlio_data.setdefault(k, []).extend(v)
            dlio_overall = max(dlio_overall, overall)

        if dlio_data:
            for k, v in dlio_data.items():
                print(f"  {label} {k}: {len(v)} events, mean={np.mean(v):.4f}s, overall={dlio_overall:.4f}s")
            dlio_datasets.append({"label": label, "data": dlio_data, "overall_time": dlio_overall})
        else:
            print(f"  Warning: No matching events found in {dlio_files}")

    # -- Generate plots --
    print(f"\nGenerating plots in: {args.output}")
    generate_plots(pure_data, pure_overall, dlio_datasets, args.output)
    print(f"\nAll plots saved to: {args.output}")


if __name__ == "__main__":
    main()
