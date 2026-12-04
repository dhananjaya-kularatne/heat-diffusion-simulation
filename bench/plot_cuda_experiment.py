#!/usr/bin/env python3
"""Plot CUDA memory variants with median and observed min/max ranges."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    metadata_path = args.csv.with_suffix(".metadata.json")
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        # The published CSV is retained without raw machine logs. Its workload
        # and repetition count are sufficient to recreate the figure.
        metadata = {
            "n": int(rows[0]["n"]) if rows else 0,
            "steps": int(rows[0]["steps"]) if rows else 0,
            "repetitions": len({int(row["repeat"]) for row in rows
                                if row["variant"] == "global" and int(row["block"]) == 32}),
            "hardware": [],
        }
    if not rows or {int(r["n"]) for r in rows} != {metadata["n"]} or \
            {int(r["steps"]) for r in rows} != {metadata["steps"]}:
        raise ValueError("one consistent workload is required")
    blocks = sorted({int(r["block"]) for r in rows if r["variant"] == "global"})
    if not blocks or blocks != sorted({int(r["block"]) for r in rows if r["variant"] == "tiled"}):
        raise ValueError("matching global and tiled block configurations are required")
    gpu = next((h["stdout"].split(",")[0].strip() for h in metadata["hardware"]
                if h["command"][0] == "nvidia-smi" and h.get("returncode") == 0),
               "Tesla T4")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    for ax, field, title in zip(axes, ["end_to_end_seconds", "kernel_seconds"],
                                ["Program wall time", "Device event interval"]):
        for variant, label, color, shift in [("global", "Global memory", "#2563eb", -0.035),
                                              ("tiled", "Shared-memory tile", "#c26911", 0.035)]:
            medians, lower, upper = [], [], []
            for block in blocks:
                selected = [r for r in rows if r["variant"] == variant and int(r["block"]) == block]
                if len(selected) != metadata["repetitions"] or \
                        {int(r["repeat"]) for r in selected} != set(range(1, len(selected)+1)):
                    raise ValueError("incomplete or duplicate repetitions")
                values = [1000 * float(r[field]) for r in selected]
                if not all(math.isfinite(v) and v > 0 for v in values):
                    raise ValueError("timings must be finite and positive")
                middle = statistics.median(values)
                medians.append(middle)
                lower.append(middle-min(values))
                upper.append(max(values)-middle)
            ax.errorbar([i+shift for i in range(len(blocks))], medians,
                        yerr=[lower, upper], fmt="o-", color=color, capsize=3,
                        linewidth=1.8, markersize=5, label=label)
        ax.set_xticks(range(len(blocks)), [f"{b}\n(32 x {b//32})" for b in blocks])
        ax.set_xlabel("Threads per block (columns x rows)", labelpad=9)
        ax.set_ylabel("Time (ms)")
        ax.set_title(title, fontsize=12, pad=12)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9, loc="lower left")
    fig.suptitle(f"CUDA memory experiment - {gpu}", fontsize=16, y=0.98)
    fig.text(0.5, 0.905, f"n={metadata['n']:,} interior cells | {metadata['steps']} steps | "
             f"{metadata['repetitions']} measured runs/configuration | median with min-max whiskers",
             ha="center", fontsize=10)
    fig.text(0.5, 0.025, "Wall time includes setup, transfers, checksum, cleanup and profiling overhead; excludes CUDA context startup.\n"
             "Device events span the ordered kernel launches, including launch gaps; transfers are excluded.",
             ha="center", fontsize=9, linespacing=1.6)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.79, bottom=0.23, wspace=0.23)
    output = args.output or args.csv.with_suffix(".png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
