#!/usr/bin/env python3
"""
Fidelity Replot: Per-step compute overlay for Native PyTorch vs DLIO.

Reads PFW trace files, extracts forward_pass/backward_pass/compute events,
excludes warmup steps, and plots a side-by-side comparison for ResNet50 and UNet3D
showing that the two runs are similar.

Usage:
    python plot_fidelity.py \
        --resnet-pure  <path>/resnet50_pure.pfw \
        --resnet-dlio  <path>/dlio/trace-0-of-1.pfw \
        --unet-pure    <path>/unet3d_pure.pfw \
        --unet-dlio    <path>/dlio/trace-0-of-1.pfw \
        --output       <path>/fidelity_comparison.pdf

    # Single workload:
    python plot_fidelity.py \
        --resnet-pure  <path>/resnet50_pure.pfw \
        --resnet-dlio  <path>/dlio/trace-0-of-1.pfw \
        --output       <path>/fidelity_comparison.pdf
"""

import json
import argparse
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── PFW parsing ─────────────────────────────────────────────────────────────

def load_pfw_events(path: str, event_names: list[str],
                    aliases: dict[str, list[str]] | None = None) -> dict[str, list[float]]:
    """Extract duration-complete events from a PFW (Chrome-tracing JSON) file.

    Args:
        path: Path to PFW file.
        event_names: Canonical event names to collect.
        aliases: Optional mapping from canonical name to alternative names
                 that should also match (e.g. {'compute': ['TorchFramework.compute']}).

    Returns {event_name: [duration_seconds, ...]} in encounter order.
    """
    # Build reverse lookup: trace_name -> canonical_name
    lookup: dict[str, str] = {}
    for n in event_names:
        lookup[n] = n
        if aliases and n in aliases:
            for alias in aliases[n]:
                lookup[alias] = n

    results: dict[str, list[float]] = {n: [] for n in event_names}
    with open(path) as f:
        for line in f:
            line = line.strip().rstrip(',')
            if not line or line in ('[]', '[', ']'):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get('ph') != 'X':          # duration-complete events only
                continue
            name = ev.get('name', '')
            canonical = lookup.get(name)
            if canonical is not None:
                dur_us = ev.get('dur', 0)     # microseconds
                results[canonical].append(dur_us / 1e6)  # → seconds
    return results


# Aliases: DLIO traces use different event names than the pure PyTorch trace
COMPUTE_ALIASES = {
    'compute': ['TorchFramework.compute'],
    'forward_pass': ['PyTorchLayers.forward_pass'],
    'backward_pass': ['PyTorchLayers.backward_pass'],
}


# ── Plotting ────────────────────────────────────────────────────────────────

def plot_single_workload(ax, pure_vals, dlio_vals, title, warmup=2):
    """Plot per-step overlay of compute duration for one workload."""
    pure = pure_vals[warmup:]
    dlio = dlio_vals[warmup:]
    n = min(len(pure), len(dlio))
    pure, dlio = pure[:n], dlio[:n]
    steps = np.arange(warmup + 1, warmup + 1 + n)

    ax.plot(steps, [v * 1000 for v in pure], 'o-', label='Native PyTorch',
            color='#2196F3', markersize=4, linewidth=1.5)
    ax.plot(steps, [v * 1000 for v in dlio], 's--', label='DLIO (compute enabled)',
            color='#FF9800', markersize=4, linewidth=1.5)

    # Shade the region between them
    ax.fill_between(steps,
                    [v * 1000 for v in pure],
                    [v * 1000 for v in dlio],
                    alpha=0.15, color='gray')

    # Annotate median difference
    med_pure = np.median(pure) * 1000
    med_dlio = np.median(dlio) * 1000
    rel_diff = abs(med_dlio - med_pure) / med_pure * 100
    ax.text(0.97, 0.95,
            f'Median diff: {rel_diff:.1f}%\n'
            f'Native: {med_pure:.1f} ms\n'
            f'DLIO:   {med_dlio:.1f} ms',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8, family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='gray', alpha=0.9))

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('Compute Duration (ms)')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))


def main():
    parser = argparse.ArgumentParser(description='Fidelity comparison plot')
    parser.add_argument('--resnet-pure', type=str, help='ResNet pure PyTorch PFW')
    parser.add_argument('--resnet-dlio', type=str, help='ResNet DLIO PFW')
    parser.add_argument('--unet-pure', type=str, help='UNet3D pure PyTorch PFW')
    parser.add_argument('--unet-dlio', type=str, help='UNet3D DLIO PFW')
    parser.add_argument('--output', type=str, default='fidelity_comparison.pdf',
                        help='Output file path')
    parser.add_argument('--warmup', type=int, default=2,
                        help='Number of warmup steps to exclude (default: 2)')
    args = parser.parse_args()

    has_resnet = args.resnet_pure and args.resnet_dlio
    has_unet = args.unet_pure and args.unet_dlio

    if not has_resnet and not has_unet:
        parser.error('Provide at least one workload pair (--resnet-* or --unet-*)')

    ncols = bool(has_resnet) + bool(has_unet)
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 3.5))
    if ncols == 1:
        axes = [axes]

    idx = 0
    if has_resnet:
        pure_ev = load_pfw_events(args.resnet_pure, ['compute'], COMPUTE_ALIASES)
        dlio_ev = load_pfw_events(args.resnet_dlio, ['compute'], COMPUTE_ALIASES)
        print(f'ResNet pure compute events: {len(pure_ev["compute"])}')
        print(f'ResNet DLIO compute events: {len(dlio_ev["compute"])}')
        plot_single_workload(axes[idx], pure_ev['compute'], dlio_ev['compute'],
                             'ResNet-50', warmup=args.warmup)
        idx += 1

    if has_unet:
        pure_ev = load_pfw_events(args.unet_pure, ['compute'], COMPUTE_ALIASES)
        dlio_ev = load_pfw_events(args.unet_dlio, ['compute'], COMPUTE_ALIASES)
        print(f'UNet pure compute events: {len(pure_ev["compute"])}')
        print(f'UNet DLIO compute events: {len(dlio_ev["compute"])}')
        plot_single_workload(axes[idx], pure_ev['compute'], dlio_ev['compute'],
                             'UNet-3D', warmup=args.warmup)

    fig.suptitle('Fidelity Validation: DLIO Reproduces Native PyTorch Training',
                 fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()

    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(outpath), dpi=300, bbox_inches='tight')
    print(f'Saved: {outpath}')

    # Also save PNG if output is PDF
    if outpath.suffix == '.pdf':
        png_path = outpath.with_suffix('.png')
        fig.savefig(str(png_path), dpi=300, bbox_inches='tight')
        print(f'Saved: {png_path}')


if __name__ == '__main__':
    main()
