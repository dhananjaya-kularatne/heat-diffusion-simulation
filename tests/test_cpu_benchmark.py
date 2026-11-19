#!/usr/bin/env python3
"""Validate CPU benchmark integrity with temporary fake executables."""
import csv
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
impl = Path(sys.argv[0]).name
count = int(os.environ.get('OMP_NUM_THREADS', '1')) if impl == 'openmp' else int(os.environ.get('FAKE_RANKS', '1'))
mode = os.environ.get('FAKE_MODE', '') if impl != 'serial' else ''
n = int(sys.argv[1])
print(f'{impl} checksum {n + (mode == "wrong_checksum"):.6f}')
if mode == 'duplicate': print(f'{impl} checksum {n:.6f}')
seconds = '0.040000' if impl == 'serial' else '0.010000'
if mode == 'zero_time': seconds = '0.000000'
settings = ''
if impl == 'openmp':
    assert os.environ['OMP_DYNAMIC'] == 'FALSE'
    assert os.environ['OMP_PROC_BIND'] == 'FALSE'
    if mode == 'wrong_omp_count': count = max(1, count-1)
    settings = f'threads={count}  '
elif impl == 'mpi':
    if mode == 'wrong_mpi_count': count += 1
    settings = f'procs={count}  active={count}  '
print(f'{impl}  n={n}  {settings}time={seconds} s', file=sys.stderr)
sys.exit(3 if mode == 'failure' else 0)
'''
LAUNCHER = r'''#!/usr/bin/env python3
import os
import subprocess
import sys
args = sys.argv[1:]
mpich = os.environ.get('FAKE_MPI_FAMILY') == 'mpich'
if args == ['--version']:
    print('HYDRA test' if mpich else 'mpirun.openmpi (PRRTE) 3.0.10', file=sys.stderr)
    sys.exit(0)
if not mpich:
    assert args[:4] == ['--oversubscribe','--use-hwthread-cpus','--bind-to','none'], args
    args = args[4:]
assert args[0] == '-np'
env = os.environ.copy()
env['FAKE_RANKS'] = args[1]
sys.exit(subprocess.run(args[2:], env=env).returncode)
'''


class CPUBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='se3082-cpu-collector-')
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        for impl in ['serial', 'openmp', 'mpi']:
            path = self.work/impl
            path.write_text(PROGRAM, encoding='utf-8')
            path.chmod(0o755)
        self.launcher = self.work/'launcher'
        self.launcher.write_text(LAUNCHER, encoding='utf-8')
        self.launcher.chmod(0o755)
        self.output = self.work/'samples.csv'

    def run_collector(self, mode='', family='openmpi'):
        env = os.environ.copy()
        env.pop('MPIEXEC_FLAGS', None)
        env.update(MPIEXEC=str(self.launcher), FAKE_MODE=mode, FAKE_MPI_FAMILY=family)
        return subprocess.run(['python3', str(ROOT/'bench/benchmark_cpu.py'), '--n', '1024',
                              '--counts', '1', '2', '--reps', '2', '--environment', 'test_cpu',
                              '--serial', str(self.work/'serial'), '--openmp', str(self.work/'openmp'),
                              '--mpi', str(self.work/'mpi'), '--output', str(self.output)],
                              cwd=self.work, env=env, text=True, capture_output=True, timeout=90)

    def test_measured_counts_exclude_warmups_and_preserve_course_csv(self):
        course = self.work/'results/timings.csv'
        course.parent.mkdir()
        course.write_text('preserve course samples\n')
        run = self.run_collector()
        self.assertEqual(run.returncode, 0, run.stderr)
        with self.output.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        for impl, counts in [('serial',[1]), ('openmp',[1,2]), ('mpi',[1,2])]:
            for count in counts:
                selected = [r for r in rows if r['impl'] == impl and r['config'] == str(count)]
                self.assertEqual(len(selected), 2)
                self.assertEqual({r['repeat'] for r in selected}, {'1','2'})
        self.assertEqual({r['environment'] for r in rows}, {'test_cpu'})
        metadata = json.loads(self.output.with_suffix('.metadata.json').read_text())
        self.assertEqual(sum(r['phase'] == 'warmup' for r in metadata['runs']), 5)
        self.assertEqual(sum(r['phase'] == 'measured' for r in metadata['runs']), 10)
        self.assertIn('--use-hwthread-cpus', metadata['mpi_command'])
        self.assertEqual(course.read_text(), 'preserve course samples\n')
        self.assertIn('efficiency=200.00%', run.stdout)

    def test_mpich_does_not_receive_openmpi_flags(self):
        run = self.run_collector(family='mpich')
        self.assertEqual(run.returncode, 0, run.stderr)
        metadata = json.loads(self.output.with_suffix('.metadata.json').read_text())
        self.assertEqual(metadata['mpi_command'], [str(self.launcher)])

    def test_wrong_checksum_and_duplicate_output_cannot_be_samples(self):
        for mode in ['wrong_checksum', 'duplicate']:
            with self.subTest(mode=mode):
                run = self.run_collector(mode)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse(self.output.exists())

    def test_nonzero_exit_cannot_be_a_sample(self):
        run = self.run_collector('failure')
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('failed (3)', run.stderr)
        self.assertFalse(self.output.exists())

    def test_actual_team_or_process_count_must_match_request(self):
        for mode in ['wrong_omp_count', 'wrong_mpi_count']:
            with self.subTest(mode=mode):
                run = self.run_collector(mode)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn('requested', run.stderr)
                self.assertFalse(self.output.exists())

    def test_nonpositive_timing_is_rejected(self):
        run = self.run_collector('zero_time')
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_existing_results_are_not_overwritten(self):
        self.output.write_text('previous measurements\n')
        run = self.run_collector()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('output exists', run.stderr)
        self.assertEqual(self.output.read_text(), 'previous measurements\n')


if __name__ == '__main__':
    unittest.main(verbosity=2)
