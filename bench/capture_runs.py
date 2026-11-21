#!/usr/bin/env python3
"""Capture checksum-validated executions for screenshots and demonstrations.

Single executions are correctness evidence, not a repeated performance study.
The solvers run in scratch directories so captured benchmark data stay intact.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile

from benchmark_cpu import mpi_command, run_sample as cpu_sample
from benchmark_cuda import capture, file_hash, positive, run_sample as gpu_sample

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--impl', choices=['openmp','mpi','cuda','cpu','all'], default='all')
    parser.add_argument('--n', type=positive, default=4000000)
    parser.add_argument('--binary-dir', type=Path, default=ROOT/'build')
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory')
    parser.add_argument('--timeout', type=positive, default=120)
    args = parser.parse_args()
    selected = (['openmp','mpi'] if args.impl == 'cpu' else
                ['openmp','mpi','cuda'] if args.impl == 'all' else [args.impl])
    binaries = {name:(args.binary_dir/name).resolve() for name in ['serial', *selected]}
    for path in binaries.values():
        if not path.is_file(): parser.error(f'missing executable: {path}')
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f'output exists; choose a fresh directory: {output}')
    course = ROOT/'results/timings.csv'
    original = file_hash(course) if course.exists() else None
    sources = ['src/common.h','src/heat.h','src/serial/main.c','Makefile',
               'bench/capture_runs.py','bench/benchmark_cpu.py','bench/benchmark_cuda.py']
    sources += [f'src/{impl}/main.'+('cu' if impl=='cuda' else 'c') for impl in selected]
    record = dict(started_utc=datetime.now(timezone.utc).isoformat(), purpose='execution evidence; not benchmark samples',
                  platform=platform.platform(), n=args.n, steps=100, implementations=selected,
                  source_sha256={s:file_hash(ROOT/s) for s in sources},
                  binary_sha256={k:file_hash(v) for k,v in binaries.items()},
                  environment={k:os.environ.get(k) for k in ['OMP_WAIT_POLICY','GOMP_SPINCOUNT','MPIEXEC','MPIEXEC_FLAGS']},
                  hardware=[capture(c) for c in [['uname','-a'],['lscpu'],['cc','--version']]],
                  runs=[], complete=False)
    if 'cuda' in selected: record['hardware'] += [capture(['nvidia-smi']),capture(['nvcc','--version'])]
    if 'mpi' in selected: record['hardware'] += [capture(shlex.split(os.environ.get('MPIEXEC','mpirun'))+['--version'])]
    status = 0
    with (output/'execution.log').open('w',encoding='utf-8') as log:
        def emit(text):
            print(text,flush=True)
            log.write(text+'\n')
            log.flush()
        emit(f'Execution evidence: n={args.n}, steps=100; single runs, not benchmark medians.')
        try:
            launcher = mpi_command() if 'mpi' in selected else []
            with tempfile.TemporaryDirectory(prefix='se3082-execution-') as folder:
                scratch=Path(folder)
                (scratch/'results').mkdir()
                def save(row, details):
                    record['runs'].append({'sample':row, **details})
                    emit('$ '+shlex.join(details['command']))
                    if details.get('omp_settings'): emit('OpenMP settings: '+json.dumps(details['omp_settings'],sort_keys=True))
                    emit(details['stdout'].rstrip())
                    emit(details['stderr'].rstrip())
                    emit('PASS: serial checksum and requested configuration validated.\n')
                row, details=cpu_sample(binaries['serial'],'serial',1,args.n,1,scratch,None,[],args.timeout,'execution')
                expected=row['checksum']
                save(row,details)
                for impl in selected:
                    emit('=== '+impl.upper()+' ===')
                    for count in ([32,64,128,256,512,1024] if impl=='cuda' else [1,2,4,8,16]):
                        if impl=='cuda':
                            row,details=gpu_sample(binaries[impl],'global',count,args.n,1,scratch,expected,args.timeout,True)
                        else:
                            row,details=cpu_sample(binaries[impl],impl,count,args.n,1,scratch,expected,launcher,args.timeout,'execution')
                        save(row,details)
                record['complete']=True
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
            record['error']=str(error)
            emit('FAILED: '+str(error))
            status=1
        finally:
            current=file_hash(course) if course.exists() else None
            record['course_csv_unchanged']=current==original
            record['course_csv_sha256']=current
            if current!=original:
                record['complete']=False
                emit('FAILED: course CSV changed during capture')
                status=1
            record['finished_utc']=datetime.now(timezone.utc).isoformat()
            (output/'execution.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return status


if __name__=='__main__':
    sys.exit(main())
