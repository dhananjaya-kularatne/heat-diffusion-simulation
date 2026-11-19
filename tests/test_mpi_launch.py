#!/usr/bin/env python3
"""Exercise MPI launcher compatibility and checker failures with test doubles.

These tests check orchestration, not MPICH's actual MPI implementation.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from test_mpi import mpi_launcher

ROOT = Path(__file__).resolve().parents[1]

FAKE_LAUNCHER = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys

kind = os.environ.get("MPI_FAKE_KIND", "openmpi")
args = sys.argv[1:]
if args == ["--version"]:
    banner = {"openmpi": "Open MPI test launcher", "openrte": "mpirun.openmpi (OpenRTE) 4.1.6",
              "prrte": "mpirun.openmpi (PRRTE) 3.0.10", "mpich": "HYDRA test launcher"}[kind]
    stream = sys.stderr if os.environ.get("MPI_FAKE_VERSION_STREAM") == "stderr" else sys.stdout
    print(banner, file=stream)
    sys.exit(0)
has_flag = "--oversubscribe" in args
if has_flag != (kind in ("openmpi", "openrte", "prrte")):
    print("unsupported or missing launcher option", file=sys.stderr)
    sys.exit(255)
if has_flag:
    args.remove("--oversubscribe")
if len(args) < 4 or args[0] != "-np" or int(args[1]) <= 0:
    sys.exit(2)
with Path(os.environ["MPI_FAKE_RECORD"]).open("a") as stream:
    stream.write(json.dumps(args) + "\n")
for _ in range(int(os.environ.get("MPI_FAKE_COPIES", "1"))):
    run = subprocess.run(args[2:])
    if run.returncode:
        sys.exit(run.returncode)
status = int(os.environ.get("MPI_FAKE_EXIT", "0"))
if status:
    print("simulated MPI launcher error", file=sys.stderr)
sys.exit(status)
'''


class MPILaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="se3082-mpi-tools-")
        self.work = Path(self.temp.name)
        shutil.copy2(ROOT/'Makefile', self.work/'Makefile')
        (self.work/'bench').mkdir()
        shutil.copy2(ROOT/'bench'/'run_benchmarks.sh', self.work/'bench'/'run_benchmarks.sh')
        (self.work/'build').mkdir()
        for name in ['serial', 'openmp', 'mpi']:
            program = self.work/'build'/name
            program.write_text(f"#!/bin/sh\nprintf '%s\\n' '{name} checksum 7.000000'\n")
            program.chmod(0o755)
        self.launcher = self.work/'fake-mpirun'
        self.launcher.write_text(FAKE_LAUNCHER,encoding='utf-8')
        self.launcher.chmod(0o755)
        self.record = self.work/'calls.jsonl'

    def tearDown(self):
        self.temp.cleanup()

    def environment(self, kind='openmpi', status=0, copies=1, version_stream='stdout'):
        env = os.environ.copy()
        for key in ['MPIEXEC_FLAGS', 'CPU_CSV', 'CUDA_CSV']:
            env.pop(key, None)
        env.update(MPIEXEC=str(self.launcher), MPI_FAKE_KIND=kind,
                   MPI_FAKE_EXIT=str(status), MPI_FAKE_COPIES=str(copies),
                   MPI_FAKE_VERSION_STREAM=version_stream,
                   MPI_FAKE_RECORD=str(self.record), N='1024', REPS='1')
        return env

    def check(self, **settings):
        return subprocess.run(['make','check','N=1024'],env=self.environment(**settings),
                              cwd=self.work,text=True,capture_output=True,timeout=20)

    def test_openmpi_check_uses_oversubscribe(self):
        run = self.check(kind='openmpi')
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('PASS mpi',run.stdout)

    def test_openrte_alias_uses_oversubscribe(self):
        run = self.check(kind='openrte')
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('PASS mpi',run.stdout)

    def test_prrte_alias_uses_oversubscribe(self):
        run = self.check(kind='prrte')
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('PASS mpi',run.stdout)

    def test_stderr_version_banner_is_detected(self):
        run = self.check(kind='prrte',version_stream='stderr')
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('PASS mpi',run.stdout)

    def test_python_launcher_detects_all_runtime_banners(self):
        for kind in ['openmpi','openrte','prrte','mpich']:
            for stream in ['stdout','stderr']:
                with self.subTest(kind=kind,stream=stream):
                    with patch.dict(os.environ,self.environment(kind=kind,version_stream=stream),clear=True):
                        command = mpi_launcher()
                    self.assertEqual(command,[str(self.launcher)] +
                                     ([] if kind == 'mpich' else ['--oversubscribe']))

    def test_mpich_check_omits_openmpi_option(self):
        run = self.check(kind='mpich')
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertIn('PASS mpi',run.stdout)

    def test_nonzero_mpi_exit_fails_even_with_matching_output(self):
        run = self.check(status=7)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('FAIL mpi',run.stdout)
        self.assertNotIn('PASS mpi',run.stdout)
        self.assertIn('simulated MPI launcher error',run.stderr)

    def test_multiple_singleton_results_fail(self):
        run = self.check(kind='mpich',copies=4)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('expected one matching checksum line',run.stdout)
        self.assertNotIn('PASS mpi',run.stdout)

    def test_benchmark_launches_both_runtime_families(self):
        for kind, stream in [('openmpi','stdout'),('openrte','stdout'),
                             ('prrte','stdout'),('prrte','stderr'),('mpich','stdout')]:
            with self.subTest(kind=kind,stream=stream):
                self.record.write_text('')
                run = subprocess.run(['bash','bench/run_benchmarks.sh'],
                                     env=self.environment(kind=kind,version_stream=stream),cwd=self.work,
                                     text=True,capture_output=True,timeout=20)
                self.assertEqual(run.returncode,0,run.stdout+run.stderr)
                calls = [json.loads(line) for line in self.record.read_text().splitlines()]
                self.assertEqual([int(args[1]) for args in calls],[1,2,4,8,16])

    def test_benchmark_stops_after_mpi_failure(self):
        run = subprocess.run(['bash','bench/run_benchmarks.sh'],
                             env=self.environment(status=7),cwd=self.work,
                             text=True,capture_output=True,timeout=20)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('MPI run failed',run.stderr)
        self.assertIn('simulated MPI launcher error',
                      (self.work/'results'/'bench.log').read_text())

    def test_benchmark_preserves_assembled_results(self):
        (self.work/'results').mkdir()
        (self.work/'results'/'timings.csv').write_text('preserve captured measurements\n')
        (self.work/'results'/'timings.metadata.json').write_text('{}')
        run = subprocess.run(['bash','bench/run_benchmarks.sh'],env=self.environment(),
                             cwd=self.work,text=True,capture_output=True,timeout=20)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('Assembled results already exist',run.stderr)
        self.assertEqual((self.work/'results'/'timings.csv').read_text(),'preserve captured measurements\n')

    def test_assembly_requires_both_source_files(self):
        env = self.environment()
        env['CPU_CSV'] = 'cpu.csv'
        run = subprocess.run(['bash','bench/run_benchmarks.sh'],env=env,
                             cwd=self.work,text=True,capture_output=True,timeout=20)
        self.assertNotEqual(run.returncode,0)
        self.assertIn('both CPU_CSV and CUDA_CSV',run.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
