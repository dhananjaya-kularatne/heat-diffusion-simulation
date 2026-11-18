#!/usr/bin/env python3
"""Compare CUDA variants with a serial baseline on the same machine.

Correctness-checked warm-ups and shuffled repetitions are kept apart from the
course CSV. Optional device-event measurements come from HEAT_CUDA_PROFILE=1.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [32, 64, 128, 256, 512, 1024]
FIELDS = ["variant", "block", "block_x", "block_y", "grid_x", "grid_y",
          "shared_bytes", "n", "steps", "repeat", "end_to_end_seconds",
          "kernel_seconds", "checksum"]


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def capture(command):
    try:
        run = subprocess.run(command, text=True, capture_output=True, timeout=15)
        return {"command": command, "returncode": run.returncode,
                "stdout": run.stdout, "stderr": run.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_sample(binary, variant, block, n, repeat, work, expected, timeout, profile):
    env = os.environ.copy()
    env.pop("HEAT_CUDA_PROFILE", None)
    command = [str(binary), str(n)]
    if variant != "serial":
        command.append(str(block))
        env["HEAT_CUDA_PROFILE"] = "1"
    run = subprocess.run(command, text=True, capture_output=True, cwd=work,
                         env=env, timeout=timeout)
    if run.returncode:
        raise RuntimeError(f"{variant} block={block} exited {run.returncode}:\n{run.stderr}")
    tag = "serial" if variant == "serial" else "cuda"
    match = re.fullmatch(rf"{tag} checksum (-?\d+\.\d{{6}})\n?", run.stdout)
    if not match or not math.isfinite(float(match.group(1))):
        raise RuntimeError(f"invalid {variant} checksum output: {run.stdout!r}")
    checksum = match.group(1)
    if expected is not None and checksum != expected:
        raise RuntimeError(f"{variant} block={block} checksum {checksum} != serial {expected}")
    timing = re.search(r"\btime=([0-9.eE+-]+) s\b", run.stderr)
    if not timing:
        raise RuntimeError(f"missing {variant} wall time: {run.stderr}")
    wall = float(timing.group(1))
    if not math.isfinite(wall) or wall <= 0:
        raise RuntimeError(f"invalid {variant} wall time: {wall}")
    event = re.search(r"^cuda_profile kernel_seconds=([0-9.eE+-]+)$",
                      run.stderr, re.MULTILINE)
    kernel = float(event.group(1)) if event else None
    if variant != "serial" and profile and kernel is None:
        raise RuntimeError(f"{variant} did not emit required device-event timing")
    if kernel is not None and (not math.isfinite(kernel) or kernel <= 0 or
                               kernel > wall + 1e-6):
        raise RuntimeError(f"invalid {variant} device-event time: {kernel}")
    rows = math.isqrt(n)
    while n % rows:
        rows -= 1
    cols = n // rows
    bx, by = (0, 0) if variant == "serial" else (32, block // 32)
    if variant != "serial" and f"block={block} ({bx}x{by})" not in run.stderr:
        raise RuntimeError(f"{variant} did not confirm the requested block geometry")
    kind = re.search(r"\bkernel=(global|tiled)\b", run.stderr)
    if (kind and kind.group(1) != variant) or (variant == "tiled" and not kind):
        raise RuntimeError(f"{variant} executable did not confirm the requested kernel")
    row = dict(zip(FIELDS, [variant, block, bx, by,
               (cols + bx - 1) // bx if bx else 0,
               (rows + by - 1) // by if by else 0,
               (bx+2) * (by+2) * 8 if variant == "tiled" else 0,
               n, 100, repeat, wall, kernel if kernel is not None else "", checksum]))
    return row, {"command": command, "stdout": run.stdout, "stderr": run.stderr}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=positive, default=4000000)
    parser.add_argument("--reps", type=positive, default=5)
    parser.add_argument("--warmups", type=positive, default=1)
    parser.add_argument("--blocks", type=positive, nargs="+", default=BLOCKS)
    parser.add_argument("--serial", type=Path, default=ROOT / "build/serial")
    parser.add_argument("--global-binary", type=Path, default=ROOT / "build/cuda")
    parser.add_argument("--tiled-binary", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/cuda_experiment.csv")
    parser.add_argument("--require-profile", action="store_true")
    parser.add_argument("--timeout", type=positive, default=120)
    parser.add_argument("--seed", type=int, default=3082)
    args = parser.parse_args(argv)
    if len(set(args.blocks)) != len(args.blocks) or any(
            b < 32 or b > 1024 or b % 32 for b in args.blocks):
        parser.error("blocks must be distinct multiples of 32 from 32 through 1024")
    binaries = {"serial": args.serial.resolve(), "global": args.global_binary.resolve()}
    if args.tiled_binary:
        binaries["tiled"] = args.tiled_binary.resolve()
    for binary in binaries.values():
        if not binary.is_file():
            parser.error(f"missing executable: {binary}")
    output = args.output.resolve()
    metadata_path = output.with_suffix(".metadata.json")
    for path in [output, metadata_path]:
        if path.exists():
            parser.error(f"output exists; choose a new --output path: {path}")
    configs = [("serial", 0)] + [(v, b) for v in binaries if v != "serial" for b in args.blocks]
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "n": args.n, "steps": 100,
        "repetitions": args.reps, "warmups_per_configuration": args.warmups,
        "seed": args.seed, "blocks": args.blocks,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "hardware": [capture(c) for c in [
            ["lscpu"], ["cc", "--version"], ["nvcc", "--version"],
            ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"]]],
        "binary_sha256": {v: file_hash(p) for v, p in binaries.items()},
        "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                          [ROOT / "src/common.h", ROOT / "src/heat.h", ROOT / "src/serial/main.c",
                           ROOT / "src/cuda/main.cu", ROOT / "Makefile", Path(__file__).resolve()]},
        "build_environment": {key: os.environ.get(key) for key in
                              ["CC", "CFLAGS", "NVCC", "NVCCFLAGS", "CUDA_ARCH"]},
        "wall_scope": "program wall time, including allocation, initialization, transfers, updates, checksum and cleanup; excludes CUDA context startup; profiling adds event setup/record/destroy overhead",
        "event_scope": "optional default-stream event interval around 100 kernel launches, including any launch gaps; excludes transfers",
        "runs": [],
    }
    samples = []
    expected = None
    with tempfile.TemporaryDirectory(prefix="se3082-cuda-bench-") as folder:
        work = Path(folder)
        # Program-written timing rows stay here, apart from the final course CSV.
        (work / "results").mkdir()
        for variant, block in configs:
            for warmup in range(args.warmups):
                row, log = run_sample(binaries[variant], variant, block, args.n, 0,
                                      work, expected, args.timeout, args.require_profile)
                expected = row["checksum"] if expected is None else expected
                metadata["runs"].append({"phase": "warmup", "index": warmup+1, **log})
        generator = random.Random(args.seed)
        for repeat in range(1, args.reps+1):
            schedule = configs[:]
            generator.shuffle(schedule)
            for variant, block in schedule:
                row, log = run_sample(binaries[variant], variant, block, args.n, repeat,
                                      work, expected, args.timeout, args.require_profile)
                samples.append(row)
                metadata["runs"].append({"phase": "measured", "repeat": repeat, **log})
            print(f"Completed repetition {repeat}/{args.reps}", flush=True)
    metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    serial = statistics.median(r["end_to_end_seconds"] for r in samples if r["variant"] == "serial")
    print(f"Serial median: {serial:.6f} s; n={args.n}; 100 steps")
    for variant, block in configs[1:]:
        selected = [r for r in samples if r["variant"] == variant and r["block"] == block]
        wall = statistics.median(r["end_to_end_seconds"] for r in selected)
        kernels = [r["kernel_seconds"] for r in selected if r["kernel_seconds"] != ""]
        event = f"; device={statistics.median(kernels):.9f} s" if kernels else ""
        print(f"{variant:6} block={block:4}: wall={wall:.6f} s; speedup={serial/wall:.3f}x{event}")
    print(f"Saved {len(samples)} samples: {output}\nMetadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
