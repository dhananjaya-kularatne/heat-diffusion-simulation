#!/usr/bin/env python3
"""Assemble course timings while keeping each machine's serial baseline."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

from benchmark_cuda import file_hash

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ['impl', 'config', 'n', 'seconds', 'environment', 'repeat', 'checksum']


def read_source(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    metadata = json.loads(path.with_suffix('.metadata.json').read_text(encoding='utf-8'))
    return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', type=Path, required=True)
    parser.add_argument('--cuda', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'results/timings.csv')
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    sidecar = output.with_suffix('.metadata.json')
    inputs = {p for source in [args.cpu.resolve(), args.cuda.resolve()]
              for p in [source, source.with_suffix('.metadata.json')]}
    if output in inputs or sidecar in inputs:
        parser.error('assembled output must not replace a captured source file')
    if not args.replace and (output.exists() or sidecar.exists()):
        parser.error('output exists; preserve it or explicitly use --replace')
    cpu, cpu_meta = read_source(args.cpu)
    gpu, gpu_meta = read_source(args.cuda)
    if cpu_meta['n'] != gpu_meta['n'] or cpu_meta['steps'] != gpu_meta['steps']:
        raise ValueError('CPU and CUDA sources must use the same workload')
    cpu_env, gpu_env = cpu_meta['environment'], 'colab_t4'
    if cpu_env == gpu_env:
        raise ValueError('different hardware environments need distinct identifiers')
    combined = []
    for row in cpu:
        if row['impl'] not in ['serial', 'openmp', 'mpi'] or row['environment'] != cpu_env:
            raise ValueError('unexpected CPU implementation or environment')
        combined.append({k: row[k] for k in FIELDS})
    for row in gpu:
        if row['variant'] not in ['serial', 'global']:
            continue
        combined.append(dict(zip(FIELDS, [
            'serial' if row['variant'] == 'serial' else 'cuda',
            '1' if row['variant'] == 'serial' else row['block'], row['n'],
            row['end_to_end_seconds'], gpu_env, row['repeat'], row['checksum']])))
    grouped = {}
    for row in combined:
        if int(row['n']) != cpu_meta['n'] or not math.isfinite(float(row['seconds'])) or float(row['seconds']) <= 0:
            raise ValueError('invalid measurement or mixed workload')
        grouped.setdefault((row['environment'], row['impl'], int(row['config'])), []).append(row)
    expected = {(cpu_env, 'serial', 1), (gpu_env, 'serial', 1)}
    expected |= {(cpu_env, impl, c) for impl in ['openmp', 'mpi'] for c in cpu_meta['counts']}
    expected |= {(gpu_env, 'cuda', c) for c in gpu_meta['blocks']}
    if set(grouped) != expected or len({r['checksum'] for r in combined}) != 1:
        raise ValueError('missing configurations or inconsistent checksums')
    for (env, _, _), rows in grouped.items():
        reps = cpu_meta['repetitions'] if env == cpu_env else gpu_meta['repetitions']
        if len(rows) != reps or {int(r['repeat']) for r in rows} != set(range(1, reps+1)):
            raise ValueError('missing or duplicate repetitions')
    impl_order = {'serial': 0, 'openmp': 1, 'mpi': 2, 'cuda': 3}
    combined.sort(key=lambda r: (r['environment'] != cpu_env, impl_order[r['impl']],
                                 int(r['config']), int(r['repeat'])))
    host = (cpu_meta.get('host_metadata') or {}).get('windows_hardware', {}).get('cpu', {})
    cpu_name = host.get('Name', 'CPU').replace('(R)', '').replace('(TM)', '')
    gpu_name = next(h['stdout'].split(',')[0].strip() for h in gpu_meta['hardware']
                    if h['command'][0] == 'nvidia-smi' and h.get('returncode') == 0)
    metadata = {
        'n': cpu_meta['n'], 'steps': cpu_meta['steps'], 'aggregation': 'median of measured repetitions; warm-ups excluded',
        'environment_descriptions': {cpu_env: f'WSL - {cpu_name}, {len(cpu_meta["cpu_affinity"])} logical CPUs',
                                     gpu_env: f'Colab - {gpu_name}, {len(gpu_meta["cpu_affinity"])} host logical CPUs'},
        'timing_scopes': {cpu_env: cpu_meta['timing_scope'], gpu_env: gpu_meta['wall_scope']},
        'cpu_omp_wait_policy': sorted({str(r['omp_settings'].get('OMP_WAIT_POLICY')) for r in cpu_meta['runs'] if r['impl'] == 'openmp'}),
        'selection': 'all CPU configurations; CUDA global-memory variant; each environment retains its own serial rows',
        'sources': [{'csv': str(p.relative_to(ROOT)), 'csv_sha256': file_hash(p),
                     'metadata_sha256': file_hash(p.with_suffix('.metadata.json'))}
                    for p in [args.cpu.resolve(), args.cuda.resolve()]],
        'comparison_limit': 'different machines and GPU profiling overhead; cross-environment time bars do not isolate the programming model',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(combined)
    metadata['csv_sha256'] = file_hash(output)
    sidecar.write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    print(f'Assembled {len(combined)} measured rows in {output}; two separate serial baselines retained.')


if __name__ == '__main__':
    main()
