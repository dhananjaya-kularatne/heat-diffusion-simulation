#!/usr/bin/env python3
"""SE3082 Assignment 03 - turn results/timings.csv into the required graphs.

Produces, in results/:
    openmp_scaling.png   threads vs time, threads vs speedup
    mpi_scaling.png      processes vs time, processes vs speedup
    cuda_blocksize.png   block size vs time, block size vs speedup
    comparison.png       best of each implementation side by side

Run after bench/run_benchmarks.sh. Requires matplotlib (pip install matplotlib).
"""
import csv, os, statistics, sys
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib not installed:  pip install matplotlib")

CSV = "results/timings.csv"
if not os.path.exists(CSV):
    sys.exit(f"{CSV} not found - run bench/run_benchmarks.sh first")

rows = defaultdict(list)
with open(CSV) as f:
    for r in csv.DictReader(f):
        rows[(r["impl"], int(r["config"]))].append(float(r["seconds"]))

# median of repetitions is more robust than the mean on a shared machine
med = {k: statistics.median(v) for k, v in rows.items()}
serial = med.get(("serial", 1))
if serial is None:
    sys.exit("no serial baseline in timings.csv - speedup cannot be computed")
print(f"serial baseline: {serial:.6f} s")


def panel(impl, xlabel, fname, title):
    pts = sorted((c, t) for (i, c), t in med.items() if i == impl)
    if not pts:
        print(f"skip {impl} (no data)")
        return
    xs = [p[0] for p in pts]
    ts = [p[1] for p in pts]
    sp = [serial / t for t in ts]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(xs, ts, "o-")
    ax[0].set_xlabel(xlabel); ax[0].set_ylabel("Execution time (s)")
    ax[0].set_title(f"{title}: time"); ax[0].grid(alpha=.3)

    ax[1].plot(xs, sp, "o-", label="measured")
    ax[1].plot(xs, xs, "--", color="grey", label="ideal")
    ax[1].set_xlabel(xlabel); ax[1].set_ylabel("Speedup vs serial")
    ax[1].set_title(f"{title}: speedup"); ax[1].grid(alpha=.3); ax[1].legend()

    fig.tight_layout()
    fig.savefig(f"results/{fname}", dpi=130)
    print(f"wrote results/{fname}")
    for x, t, s in zip(xs, ts, sp):
        print(f"   {xlabel}={x:<5} time={t:.6f}s  speedup={s:.2f}x")


panel("openmp", "Threads",    "openmp_scaling.png", "OpenMP")
panel("mpi",    "Processes",  "mpi_scaling.png",    "MPI")
panel("cuda",   "Block size", "cuda_blocksize.png", "CUDA")

# ---- cross-implementation comparison: best configuration of each ----
best = {}
for impl in ("openmp", "mpi", "cuda"):
    cand = [t for (i, c), t in med.items() if i == impl]
    if cand:
        best[impl] = min(cand)

if best:
    labels = ["serial"] + list(best)
    times  = [serial] + [best[i] for i in best]
    speeds = [1.0] + [serial / best[i] for i in best]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(labels, times);  ax[0].set_ylabel("Execution time (s)")
    ax[0].set_title("Best configuration: time"); ax[0].grid(axis="y", alpha=.3)
    ax[1].bar(labels, speeds); ax[1].set_ylabel("Speedup vs serial")
    ax[1].set_title("Best configuration: speedup"); ax[1].grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig("results/comparison.png", dpi=130)
    print("wrote results/comparison.png")
    for l, t, s in zip(labels, times, speeds):
        print(f"   {l:<8} {t:.6f}s  {s:.2f}x")
