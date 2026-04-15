#!/usr/bin/env python3
"""
Fidelity validation plots (Section 4.2).

Compares native PyTorch training against DLIO (compute=True, pytorch loader)
across forward_pass, backward_pass, compute, and total iteration time.

Pure training traces log events with category = model name.
DLIO traces log events under ai_framework / PyTorchLayers categories.

Produces:
  - Per-event box plot comparisons
  - Per-step overlay charts
  - KS test p-values for distribution similarity
  - Summary table

Usage:
    python scripts/fidelity_plot.py \\
        --pure resnet50_pure.pfw \\
        --dlio <dlio_run>/trace-0-of-1.pfw \\
        --dlio-labels DLIO-compute \\
        --output results/fidelity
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
from scipy import stats


# -- PFW parsing -------------------------------------------------------------

# Events we care about for fidelity comparison
EVENTS = ["forward_pass", "backward_pass", "compute"]

# Pure training: events are logged with name directly
PURE_EVENTS = set(EVENTS)

# DLIO event mapping — use the manually logged events from train_step
# (which have cuda.synchronize), not the @dlp.log decorator events
# (which measure unsynchronized CPU launch time).
DLIO_EVENT_MAP = {
    ("ai_framework", "TorchFramework.compute"): "compute",
    ("PyTorchLayers", "forward_pass"): "forward_pass",
    ("PyTorchLayers", "backward_pass"): "backward_pass",
}


def parse_pfw(filepath, is_dlio=False):
    """Parse a .pfw trace file and extract per-step event durations.

    Returns dict mapping event_name -> list of durations in seconds.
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
    for event_name, entries in events_raw.items():
        entries.sort(key=lambda x: x[0])
        result[event_name] = [dur / 1e6 for _, dur in entries]

    return result


def find_pfw_files(path):
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        return [os.path.join(path, f) for f in sorted(os.listdir(path))
                if f.endswith(".pfw") or f.endswith(".pfw.gz")]
    return [path] if os.path.exists(path) else []


# -- Plotting ----------------------------------------------------------------

COLORS = {"Pure Training": "#4C72B0", "DLIO": "#DD8452"}
EVENT_LABELS = {
    "forward_pass": "Forward Pass",
    "backward_pass": "Backward Pass",
    "compute": "Compute (fwd+bwd)",
}


def generate_fidelity_plots(pure_data, dlio_data, dlio_label, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    ks_results = {}

    # ── 1. Per-event box plot comparison (main fidelity figure) ──────────
    events_present = [e for e in EVENTS if e in pure_data and e in dlio_data]

    if events_present:
        n_events = len(events_present)
        fig, axes = plt.subplots(1, n_events, figsize=(5 * n_events, 5))
        if n_events == 1:
            axes = [axes]

        for ax, event in zip(axes, events_present):
            pure_t = pure_data[event]
            dlio_t = dlio_data[event]

            # Skip warmup (first 2 steps)
            pure_ss = pure_t[2:] if len(pure_t) > 4 else pure_t
            dlio_ss = dlio_t[2:] if len(dlio_t) > 4 else dlio_t

            bp = ax.boxplot(
                [pure_ss, dlio_ss],
                tick_labels=["Native PyTorch", dlio_label],
                patch_artist=True,
                widths=0.5,
            )
            bp["boxes"][0].set_facecolor(COLORS["Pure Training"])
            bp["boxes"][0].set_alpha(0.6)
            bp["boxes"][1].set_facecolor(COLORS["DLIO"])
            bp["boxes"][1].set_alpha(0.6)

            ax.set_ylabel("Time (s)")
            ax.set_title(EVENT_LABELS.get(event, event))
            ax.grid(axis="y", alpha=0.3)

            # KS test
            if len(pure_ss) >= 3 and len(dlio_ss) >= 3:
                ks_stat, p_val = stats.ks_2samp(pure_ss, dlio_ss)
                ks_results[event] = (ks_stat, p_val)
                sig = "" if p_val > 0.05 else " *"
                ax.text(0.5, 0.02, f"KS p={p_val:.3f}{sig}",
                        transform=ax.transAxes, ha="center", fontsize=8,
                        color="green" if p_val > 0.05 else "red")

        fig.suptitle("Fidelity: Native PyTorch vs DLIO", fontsize=13, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "fidelity_boxplots.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ── 2. Per-step overlay line charts ──────────────────────────────────
    for event in events_present:
        pure_t = pure_data[event]
        dlio_t = dlio_data[event]
        n = min(len(pure_t), len(dlio_t))

        fig, ax = plt.subplots(figsize=(12, 4))
        steps = np.arange(1, n + 1)
        ax.plot(steps, pure_t[:n], "o-", color=COLORS["Pure Training"],
                label="Native PyTorch", markersize=4, linewidth=1.5)
        ax.plot(steps, dlio_t[:n], "s-", color=COLORS["DLIO"],
                label=dlio_label, markersize=4, linewidth=1.5)
        ax.set_xlabel("Step")
        ax.set_ylabel("Time (s)")
        ax.set_title(f"{EVENT_LABELS.get(event, event)} - Per Step")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{event}_per_step.png"), dpi=150)
        plt.close(fig)

    # ── 3. Relative difference chart ─────────────────────────────────────
    if events_present:
        fig, ax = plt.subplots(figsize=(8, 5))

        event_labels = []
        rel_diffs = []
        for event in events_present:
            pure_ss = pure_data[event][2:] if len(pure_data[event]) > 4 else pure_data[event]
            dlio_ss = dlio_data[event][2:] if len(dlio_data[event]) > 4 else dlio_data[event]
            pure_mean = np.mean(pure_ss)
            dlio_mean = np.mean(dlio_ss)
            if pure_mean > 0:
                diff_pct = (dlio_mean - pure_mean) / pure_mean * 100
            else:
                diff_pct = 0.0
            event_labels.append(EVENT_LABELS.get(event, event))
            rel_diffs.append(diff_pct)

        colors = ["#55A868" if abs(d) < 5 else "#C44E52" for d in rel_diffs]
        bars = ax.barh(event_labels, rel_diffs, color=colors, alpha=0.8)
        ax.axvline(x=0, color="black", linewidth=0.8)
        ax.axvline(x=5, color="gray", linewidth=0.5, linestyle="--")
        ax.axvline(x=-5, color="gray", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Relative Difference (%)")
        ax.set_title("DLIO vs Native PyTorch (mean, excl warmup)")
        for bar, val in zip(bars, rel_diffs):
            x = bar.get_width()
            ax.text(x + 0.5 * np.sign(x), bar.get_y() + bar.get_height() / 2,
                    f"{val:+.1f}%", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "fidelity_relative_diff.png"), dpi=150)
        plt.close(fig)

    # ── 4. Text summary ─────────────────────────────────────────────────
    print(f"\n{'=' * 105}")
    print("FIDELITY VALIDATION SUMMARY")
    print(f"{'=' * 105}")
    header = (f"{'Event':<20} {'Source':<20} {'Steps':>6} "
              f"{'Mean (s)':>10} {'Median (s)':>10} {'Std (s)':>10} "
              f"{'KS stat':>8} {'KS p':>8} {'Match':>6}")
    print(header)
    print("-" * len(header))

    for event in EVENTS:
        for label, data in [("Native PyTorch", pure_data), (dlio_label, dlio_data)]:
            if event not in data:
                continue
            t = data[event]
            ss = t[2:] if len(t) > 4 else t
            ks_str = ""
            p_str = ""
            match_str = ""
            if label == dlio_label and event in ks_results:
                ks_stat, p_val = ks_results[event]
                ks_str = f"{ks_stat:.4f}"
                p_str = f"{p_val:.4f}"
                match_str = "YES" if p_val > 0.05 else "NO"
            print(f"{event:<20} {label:<20} {len(ss):>6} "
                  f"{np.mean(ss):>10.4f} {np.median(ss):>10.4f} {np.std(ss):>10.4f} "
                  f"{ks_str:>8} {p_str:>8} {match_str:>6}")

    if ks_results:
        all_pass = all(p > 0.05 for _, p in ks_results.values())
        print(f"\nOverall fidelity: {'PASS' if all_pass else 'FAIL'} "
              f"(KS p > 0.05 for all events: {all_pass})")


# -- Main --------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fidelity validation: native PyTorch vs DLIO")
    parser.add_argument("--pure", nargs="+", required=True,
                        help="Pure training .pfw file(s)")
    parser.add_argument("--dlio", nargs="*", default=[],
                        help="DLIO .pfw file(s) (with compute=True)")
    parser.add_argument("--dlio-labels", nargs="*", default=[],
                        help="Label for the DLIO trace")
    parser.add_argument("--output", default="results/fidelity",
                        help="Output directory for plots")
    args = parser.parse_args()

    # Parse pure traces
    pure_files = []
    for p in args.pure:
        pure_files.extend(find_pfw_files(p))
    if not pure_files:
        print(f"Error: No .pfw files found: {args.pure}")
        sys.exit(1)

    print(f"Pure training traces: {pure_files}")
    pure_data = {}
    for pf in pure_files:
        data = parse_pfw(pf, is_dlio=False)
        for k, v in data.items():
            pure_data.setdefault(k, []).extend(v)

    for k, v in pure_data.items():
        print(f"  Pure {k}: {len(v)} events, mean={np.mean(v):.4f}s")

    # Parse DLIO traces
    dlio_data = {}
    dlio_label = "DLIO"
    for i, dlio_path in enumerate(args.dlio):
        dlio_files = find_pfw_files(dlio_path)
        if not dlio_files:
            print(f"Warning: No .pfw files found: {dlio_path}")
            continue
        if i < len(args.dlio_labels):
            dlio_label = args.dlio_labels[i]
        print(f"\nDLIO trace ({dlio_label}): {dlio_files}")
        for df in dlio_files:
            data = parse_pfw(df, is_dlio=True)
            for k, v in data.items():
                dlio_data.setdefault(k, []).extend(v)

    if dlio_data:
        for k, v in dlio_data.items():
            print(f"  {dlio_label} {k}: {len(v)} events, mean={np.mean(v):.4f}s")

    if not dlio_data:
        print("\nNo DLIO data found — plotting pure training only")

    # Generate plots
    print(f"\nGenerating plots in: {args.output}")
    generate_fidelity_plots(pure_data, dlio_data, dlio_label, args.output)
    print(f"\nAll plots saved to: {args.output}")


if __name__ == "__main__":
    main()
