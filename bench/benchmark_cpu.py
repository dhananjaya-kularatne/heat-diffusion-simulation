#!/usr/bin/env python3
"""Collect checksum-validated serial/OpenMP/MPI timings in one environment."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shlex
import statistics
import subprocess
import tempfile

from benchmark_cuda import capture, file_hash, positive

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["impl", "config", "n", "seconds", "environment", "repeat", "checksum", "active_ranks"]


def mpi_command():
    command = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    if not command:
        raise ValueError("MPIEXEC cannot be empty")
    if "MPIEXEC_FLAGS" in os.environ:
        return command + shlex.split(os.environ["MPIEXEC_FLAGS"])
    version = capture(command + ["--version"])
    text = (version.get("stdout", "") + version.get("stderr", "")).lower()
    if any(name in text for name in ["open mpi", "openrte", "prrte"]):
        # Match OpenMP's use of logical processors without forcing affinity.
        command += ["--oversubscribe", "--use-hwthread-cpus", "--bind-to", "none"]
    return command


def run_sample(binary, impl, count, n, repeat, work, expected, launcher, timeout, label):
    env = os.environ.copy()
    for key in ["OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_PROC_BIND",
                "OMP_PLACES", "OMP_DISPLAY_ENV", "OMP_DISPLAY_AFFINITY", "GOMP_CPU_AFFINITY"]:
        env.pop(key, None)
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    if impl == "openmp":
        env["OMP_NUM_THREADS"] = str(count)
    command = ([*launcher, "-np", str(count)] if impl == "mpi" else []) + [str(binary), str(n)]
    run = subprocess.run(command, cwd=work, env=env, text=True,
                         capture_output=True, timeout=timeout)
    if run.returncode:
        raise RuntimeError(f"{impl}/{count} failed ({run.returncode}):\n{run.stderr}")
    answer = re.fullmatch(rf"{impl} checksum (-?\d+\.\d{{6}})\n?", run.stdout)
    if not answer or not math.isfinite(float(answer.group(1))):
        raise RuntimeError(f"invalid {impl} checksum output: {run.stdout!r}")
    checksum = answer.group(1)
    if expected is not None and checksum != expected:
        raise RuntimeError(f"{impl}/{count} checksum {checksum} != serial {expected}")
    timing = re.findall(rf"^{impl}\s+n=(\d+)\s+(.*?)time=([0-9.eE+-]+) s$",
                        run.stderr, re.MULTILINE)
    if len(timing) != 1 or int(timing[0][0]) != n:
        raise RuntimeError(f"invalid {impl} timing record: {run.stderr}")
    seconds = float(timing[0][2])
    if not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError(f"invalid {impl} time: {seconds}")
    active = ""
    if impl == "openmp":
        team = re.fullmatch(r"threads=(\d+)\s+", timing[0][1])
        if not team or int(team.group(1)) != count:
            raise RuntimeError(f"OpenMP did not use the requested {count} threads")
    elif impl == "mpi":
        ranks = re.fullmatch(r"procs=(\d+)\s+active=(\d+)\s+", timing[0][1])
        rows = math.isqrt(n)
        while n % rows:
            rows -= 1
        if not ranks or int(ranks.group(1)) != count or int(ranks.group(2)) != min(rows, count):
            raise RuntimeError(f"MPI did not report the requested {count} ranks and expected active rows")
        active = int(ranks.group(2))
    row = dict(zip(FIELDS, [impl, count, n, seconds, label, repeat, checksum, active]))
    return row, {"command": command, "stdout": run.stdout, "stderr": run.stderr,
                 "omp_settings": {k: env.get(k) for k in
                                  ["OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT"]}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=positive, default=4000000)
    parser.add_argument("--counts", type=positive, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--reps", type=positive, default=5)
    parser.add_argument("--warmups", type=positive, default=1)
    parser.add_argument("--seed", type=int, default=3082)
    parser.add_argument("--timeout", type=positive, default=120)
    parser.add_argument("--environment", default="wsl_cpu")
    parser.add_argument("--output", type=Path, default=ROOT/"results/cpu_experiment.csv")
    parser.add_argument("--host-metadata", type=Path)
    for impl in ["serial", "openmp", "mpi"]:
        parser.add_argument(f"--{impl}", type=Path, default=ROOT/"build"/impl)
    args = parser.parse_args(argv)
    if len(set(args.counts)) != len(args.counts):
        parser.error("counts must be distinct")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.environment):
        parser.error("environment must use letters, digits, underscores or hyphens")
    output = args.output.resolve()
    metadata_file = output.with_suffix(".metadata.json")
    for path in [output, metadata_file]:
        if path.exists():
            parser.error(f"output exists; choose a new --output path: {path}")
    binaries = {impl: getattr(args, impl).resolve() for impl in ["serial", "openmp", "mpi"]}
    for binary in binaries.values():
        if not binary.is_file():
            parser.error(f"missing executable: {binary}")
    launcher = mpi_command()
    configurations = [("serial", 1)] + [(i, c) for i in ["openmp", "mpi"] for c in args.counts]
    sources = ["src/common.h", "src/heat.h", "src/serial/main.c", "src/openmp/main.c",
               "src/mpi/main.c", "Makefile", "bench/benchmark_cuda.py", "bench/benchmark_cpu.py"]
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "environment": args.environment,
        "platform": platform.platform(), "n": args.n, "steps": 100, "counts": args.counts,
        "repetitions": args.reps, "warmups_per_configuration": args.warmups, "seed": args.seed,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "mpi_command": launcher, "omp_dynamic": "FALSE", "omp_proc_bind": "FALSE",
        "hardware": [capture(c) for c in [["lscpu"], ["free", "-b"], ["uname", "-a"],
                     ["cc", "--version"], ["mpicc", "--showme:version"], launcher[:1]+["--version"]]],
        "host_metadata": json.loads(args.host_metadata.read_text(encoding="utf-8-sig")) if args.host_metadata else None,
        "source_sha256": {s: file_hash(ROOT/s) for s in sources},
        "binary_sha256": {i: file_hash(p) for i, p in binaries.items()},
        "build_environment": {k: os.environ.get(k) for k in ["CC", "CFLAGS", "MPICC", "OMPFLAG"]},
        "timing_scope": "program compute wall time includes allocation, initialization, stencil work, checksum and cleanup; MPI reports the rank maximum and includes halo exchange and gathering but excludes MPI_Init/Finalize, initial world barrier and final timing reduction",
        "placement": "OpenMP affinity disabled; Open MPI default flags disable binding and count hardware threads as slots; explicit MPIEXEC_FLAGS override automatic flags",
        "runs": [],
    }
    samples, expected = [], None
    with tempfile.TemporaryDirectory(prefix="se3082-cpu-bench-") as folder:
        work = Path(folder)
        (work/"results").mkdir()
        for impl, count in configurations:
            for warmup in range(args.warmups):
                row, log = run_sample(binaries[impl], impl, count, args.n, 0, work,
                                      expected, launcher, args.timeout, args.environment)
                expected = row["checksum"] if expected is None else expected
                metadata["runs"].append({"phase": "warmup", "impl": impl, "config": count, **log})
        randomizer = random.Random(args.seed)
        for repeat in range(1, args.reps+1):
            schedule = configurations[:]
            randomizer.shuffle(schedule)
            for impl, count in schedule:
                row, log = run_sample(binaries[impl], impl, count, args.n, repeat, work,
                                      expected, launcher, args.timeout, args.environment)
                samples.append(row)
                metadata["runs"].append({"phase": "measured", "repeat": repeat, "impl": impl, "config": count, **log})
                print(f"Repetition {repeat}/{args.reps}: {impl} config={count} {row['seconds']:.6f} s", flush=True)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["expected_checksum"] = expected
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    metadata_file.write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    baseline = statistics.median(r["seconds"] for r in samples if r["impl"] == "serial")
    print(f"Serial median: {baseline:.6f} s; checksum {expected}")
    for impl, count in configurations[1:]:
        seconds = statistics.median(r["seconds"] for r in samples if r["impl"] == impl and r["config"] == count)
        speedup = baseline/seconds
        print(f"{impl:6} {count:2}: {seconds:.6f} s; speedup={speedup:.3f}x; efficiency={100*speedup/count:.2f}%")
    print(f"Saved {len(samples)} measured samples: {output}\nMetadata: {metadata_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
