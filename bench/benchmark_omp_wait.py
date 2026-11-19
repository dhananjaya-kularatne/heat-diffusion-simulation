#!/usr/bin/env python3
"""Interleave default and passive OpenMP barrier-wait policies."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import tempfile

from benchmark_cpu import ROOT, run_sample
from benchmark_cuda import file_hash, positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=positive, default=4000000)
    parser.add_argument('--counts', type=positive, nargs='+', default=[4, 8, 16])
    parser.add_argument('--reps', type=positive, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    metadata_path = output.with_suffix('.metadata.json')
    if output.exists() or metadata_path.exists():
        parser.error('choose a new output path; existing results are preserved')
    if len(set(args.counts)) != len(args.counts):
        parser.error('counts must be distinct')
    configs = [(c, p) for c in args.counts for p in ['DEFAULT', 'PASSIVE']]
    metadata = {'started_utc': datetime.now(timezone.utc).isoformat(), 'n': args.n,
                'steps': 100, 'repetitions': args.reps, 'seed': 3082,
                'warmups_per_configuration': 1, 'counts': args.counts,
                'affinity': sorted(os.sched_getaffinity(0)), 'runs': [],
                'source_sha256': {name: file_hash(ROOT/name) for name in
                                 ['src/openmp/main.c', 'src/heat.h', 'src/common.h',
                                  'bench/benchmark_cpu.py', 'bench/benchmark_omp_wait.py']},
                'binary_sha256': file_hash(ROOT/'build/openmp'),
                'protocol': 'one serial reference; interleaved default/passive configurations; GOMP_SPINCOUNT unset; same unbound placement and dynamic teams disabled'}
    samples = []
    os.environ.pop('GOMP_SPINCOUNT', None)
    with tempfile.TemporaryDirectory(prefix='se3082-omp-wait-') as folder:
        work = Path(folder)
        (work/'results').mkdir()
        reference, log = run_sample(ROOT/'build/serial', 'serial', 1, args.n, 0,
                                    work, None, [], 120, 'wsl_cpu')
        metadata['reference'] = log
        expected = reference['checksum']
        def sample(count, policy, repeat):
            os.environ.pop('OMP_WAIT_POLICY', None)
            if policy == 'PASSIVE':
                os.environ['OMP_WAIT_POLICY'] = policy
            row, log = run_sample(ROOT/'build/openmp', 'openmp', count, args.n, repeat,
                                  work, expected, [], 120, 'wsl_cpu')
            row['policy'] = policy
            metadata['runs'].append({'phase': 'warmup' if repeat == 0 else 'measured',
                                     'repeat': repeat, 'threads': count, 'policy': policy, **log})
            return row
        for count, policy in configs:
            sample(count, policy, 0)
        randomizer = random.Random(3082)
        for repeat in range(1, args.reps+1):
            schedule = configs[:]
            randomizer.shuffle(schedule)
            for count, policy in schedule:
                row = sample(count, policy, repeat)
                samples.append(row)
                print(f'Wait policy: repetition {repeat}/{args.reps}, threads={count}, {policy}: {row["seconds"]:.6f} s', flush=True)
    metadata['finished_utc'] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    metadata_path.write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    for count, policy in configs:
        seconds = statistics.median(r['seconds'] for r in samples if r['config'] == count and r['policy'] == policy)
        print(f'threads={count:2} {policy:7}: median={seconds:.6f} s')
    print(f'Saved {len(samples)} measured policy samples: {output}')


if __name__ == '__main__':
    main()
