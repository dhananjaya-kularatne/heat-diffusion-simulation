#!/usr/bin/env python3
"""Create performance figures with environment-matched serial baselines."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from benchmark_cuda import file_hash

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=ROOT/'results/timings.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    with args.csv.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    metadata_path = args.csv.with_suffix('.metadata.json')
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        if file_hash(args.csv) != metadata['csv_sha256']:
            raise ValueError('CSV differs from its assembly metadata; regenerate the dataset')
    else:
        # Public result bundles omit raw host metadata; recover plot labels from
        # the selected CSV and the documented model configuration.
        model = (ROOT/'src/heat.h').read_text(encoding='utf-8')
        steps_match = re.search(r'^#define\s+HEAT_STEPS\s+(\d+)', model, re.MULTILINE)
        if not steps_match:
            raise ValueError('cannot determine the configured number of heat steps')
        environments = {row['environment'] for row in rows}
        metadata = {
            'n': int(rows[0]['n']) if rows else 0,
            'steps': int(steps_match.group(1)),
            'environment_descriptions': {
                env: {'wsl_cpu': 'WSL CPU', 'colab_t4': 'Google Colab Tesla T4'}.get(env, env)
                for env in environments
            },
            'cpu_omp_wait_policy': ['PASSIVE'],
        }
    if not rows or {int(r['n']) for r in rows} != {metadata['n']}:
        raise ValueError('one consistent workload is required')
    groups = {}
    for row in rows:
        seconds = float(row['seconds'])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('timings must be finite and positive')
        groups.setdefault((row['environment'], row['impl'], int(row['config'])), []).append(seconds)
    med = {k: statistics.median(v) for k, v in groups.items()}
    baselines = {env: t for (env, impl, count), t in med.items() if impl == 'serial' and count == 1}
    if any(env not in baselines for env, _, _ in groups):
        raise ValueError('every environment requires its own serial baseline')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    context = f"n={metadata['n']:,} | {metadata['steps']} steps | medians; whiskers show observed min/max"
    for impl, label, filename in [('openmp', 'Threads', 'openmp_scaling.png'),
                                   ('mpi', 'Processes', 'mpi_scaling.png'),
                                   ('cuda', 'Threads per block', 'cuda_blocksize.png')]:
        environments = {env for env, i, _ in groups if i == impl}
        if len(environments) != 1:
            raise ValueError(f'exactly one selected environment is required for {impl}')
        env = environments.pop()
        configs = sorted(c for e, i, c in groups if e == env and i == impl)
        times = [med[(env, impl, c)] for c in configs]
        minimum = [min(groups[(env, impl, c)]) for c in configs]
        maximum = [max(groups[(env, impl, c)]) for c in configs]
        speedup = [baselines[env]/t for t in times]
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2))
        axes[0].errorbar(range(len(configs)), times,
                         yerr=[[t-lo for t, lo in zip(times, minimum)],
                               [hi-t for t, hi in zip(times, maximum)]], fmt='o-', color='#2563eb', capsize=4)
        axes[1].errorbar(range(len(configs)), speedup,
                         yerr=[[s-baselines[env]/hi for s, hi in zip(speedup, maximum)],
                               [baselines[env]/lo-s for s, lo in zip(speedup, minimum)]],
                         fmt='o-', color='#18794e', capsize=4)
        axes[1].axhline(1, color='#888888', linestyle='--', linewidth=1)
        labels = [f'{c}\n(32 x {c//32})' if impl == 'cuda' else str(c) for c in configs]
        for ax in axes:
            ax.set_xticks(range(len(configs)), labels)
            ax.set_xlabel(label + (' (columns x rows)' if impl == 'cuda' else ''))
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=0.2)
            ax.spines[['top','right']].set_visible(False)
        axes[0].set_title('Program wall time')
        axes[0].set_ylabel('Execution time (s)')
        axes[1].set_title('Speedup against same-machine serial')
        axes[1].set_ylabel('Speedup (x)')
        fig.suptitle(f'{impl.upper()} - {metadata["environment_descriptions"][env]}', fontsize=14, y=0.98)
        fig.text(0.5, 0.895, context, ha='center', fontsize=10)
        scopes = {
            'cuda': 'GPU wall time includes transfers, setup, checksum, cleanup and profiling overhead; context startup is excluded.',
            'openmp': f'Unbound WSL execution; OMP wait={",".join(metadata["cpu_omp_wait_policy"])}. Team setup, synchronization and host setup/cleanup included.',
            'mpi': 'Single WSL host, unbound ranks; communication and gather included. MPI startup/finalization and timing reduction excluded.',
        }
        foot = f'Serial median: {baselines[env]:.6f} s. Speedup whiskers hold this denominator fixed; dashed line = 1x.\n' + scopes[impl]
        fig.text(0.5, 0.025, foot, ha='center', fontsize=8.5, linespacing=1.5)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.79, bottom=0.22, wspace=0.25)
        fig.savefig(args.output_dir/filename, dpi=180)
        plt.close(fig)
        print(f'Wrote {args.output_dir/filename}')
        for c, t, s in zip(configs, times, speedup):
            efficiency = '' if impl == 'cuda' else f'; efficiency={100*s/c:.2f}%'
            print(f'  {impl} {c}: {t:.6f} s; speedup={s:.3f}x{efficiency}')
    selected = []
    for env in baselines:
        selected.append((env, 'serial', 1, baselines[env]))
        for impl in ['openmp','mpi','cuda']:
            candidates = [(c, t) for (e, i, c), t in med.items() if e == env and i == impl]
            if candidates:
                c, t = min(candidates, key=lambda p: p[1])
                selected.append((env, impl, c, t))
    positions, labels, times, speeds, colors, time_lo, time_hi, speed_lo, speed_hi = [], [], [], [], [], [], [], [], []
    previous, gap = None, 0
    for k, (env, impl, c, t) in enumerate(selected):
        if previous is not None and previous != env:
            gap += 1
        positions.append(k+gap)
        labels.append(f'{impl}\n{env}' + (f'\nconfig={c}' if impl != 'serial' else ''))
        times.append(t)
        speeds.append(baselines[env]/t)
        values = groups[(env, impl, c)]
        time_lo.append(t-min(values))
        time_hi.append(max(values)-t)
        speed_lo.append(0 if impl == 'serial' else baselines[env]/t-baselines[env]/max(values))
        speed_hi.append(0 if impl == 'serial' else baselines[env]/min(values)-baselines[env]/t)
        colors.append('#2563eb' if env == selected[0][0] else '#c26911')
        previous = env
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5))
    for ax, values, errors, title, ylabel in zip(axes, [times, speeds], [[time_lo,time_hi],[speed_lo,speed_hi]],
            ['Best observed configuration: time', 'Speedup against each environment\'s serial'],
            ['Execution time (s)', 'Speedup (x)']):
        ax.bar(positions, values, yerr=errors, capsize=4, color=colors, width=0.7,
               error_kw={'elinewidth':1, 'ecolor':'#444444'})
        for x, value, hi in zip(positions, values, errors[1]):
            ax.text(x, value+hi+max(values)*0.015, f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        ax.set_xticks(positions, labels, fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(v+hi for v, hi in zip(values, errors[1]))*1.18)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Implementation comparison - separate WSL and Colab groups', fontsize=14, y=0.98)
    fig.text(0.5, 0.89, context, ha='center', fontsize=10)
    fig.text(0.5, 0.025, 'Blue = WSL CPU; orange = Colab GPU/host. Each group retains its own serial baseline.\n'
             'Different hardware and timing overheads mean cross-group time bars do not isolate the programming model.',
             ha='center', fontsize=9, linespacing=1.5)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.24, wspace=0.25)
    fig.savefig(args.output_dir/'comparison.png', dpi=180)
    plt.close(fig)
    print(f'Wrote {args.output_dir/"comparison.png"}')


if __name__ == '__main__':
    main()
