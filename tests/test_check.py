#!/usr/bin/env python3
"""Exercise checker failures and dataset preservation without requiring a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from test_mpi_launch import FAKE_LAUNCHER

ROOT = Path(__file__).resolve().parents[1]


class CorrectnessCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='se3082-check-')
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        shutil.copy2(ROOT/'Makefile', self.work/'Makefile')
        (self.work/'build').mkdir()
        (self.work/'results').mkdir()
        self.course = self.work/'results/timings.csv'
        self.course.write_text('preserve final benchmark data\n')
        for impl in ['serial','openmp','mpi','cuda']:
            self.program(impl, f'{impl} checksum 7.000000\n')
        self.launcher = self.work/'fake-mpirun'
        self.launcher.write_text(FAKE_LAUNCHER, encoding='utf-8')
        self.launcher.chmod(0o755)
        self.env = os.environ.copy()
        self.env.pop('MPIEXEC_FLAGS', None)
        self.env.update(MPIEXEC=str(self.launcher), MPI_FAKE_KIND='openmpi',
                        MPI_FAKE_RECORD=str(self.work/'calls.jsonl'), MPI_FAKE_EXIT='0',
                        MPI_FAKE_COPIES='1', MPI_FAKE_VERSION_STREAM='stdout')

    def program(self, impl, output, status=0):
        path = self.work/'build'/impl
        path.write_text('#!/usr/bin/env python3\nfrom pathlib import Path\nimport sys\n'
                        f'sys.stdout.write({output!r})\n'
                        "if Path('results').is_dir():\n"
                        "    with Path('results/timings.csv').open('a') as f: f.write('smoke timing\\n')\n"
                        f'sys.exit({status})\n', encoding='utf-8')
        path.chmod(0o755)

    def check(self, strict=0):
        return subprocess.run(['make','check','N=1024',f'REQUIRE_ALL={strict}'],
                              cwd=self.work,env=self.env,text=True,capture_output=True,timeout=20)

    def test_strict_mode_passes_with_every_matching_implementation(self):
        run = self.check(strict=1)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        for impl in ['openmp','mpi','cuda']:
            self.assertIn(f'PASS {impl}',run.stdout)
        self.assertNotIn('SKIP',run.stdout)

    def test_strict_mode_cannot_silently_skip_cuda(self):
        (self.work/'build/cuda').unlink()
        normal = self.check()
        self.assertEqual(normal.returncode,0,normal.stdout+normal.stderr)
        self.assertIn('SKIP cuda',normal.stdout)
        strict = self.check(strict=1)
        self.assertNotEqual(strict.returncode,0)
        self.assertIn('FAIL cuda',strict.stdout)

    def test_failed_serial_is_not_a_valid_reference(self):
        self.program('serial','serial checksum 7.000000\n',9)
        run = self.check()
        self.assertNotEqual(run.returncode,0)
        self.assertIn('FAIL serial',run.stdout)

    def test_reference_requires_one_well_formed_numeric_line(self):
        for output in ['', 'serial checksum nan\n','wrong checksum 7.000000\n',
                       'serial checksum 7.000000\nserial checksum 7.000000\n',
                       'serial checksum 7.000000\n\n']:
            with self.subTest(output=output):
                self.program('serial',output)
                run = self.check()
                self.assertNotEqual(run.returncode,0)
                self.assertIn('FAIL serial',run.stdout)

    def test_failed_parallel_program_cannot_pass_with_matching_output(self):
        for impl in ['openmp','cuda']:
            with self.subTest(impl=impl):
                self.program(impl,f'{impl} checksum 7.000000\n',9)
                run = self.check()
                self.assertNotEqual(run.returncode,0)
                self.assertIn(f'FAIL {impl}',run.stdout)
                self.assertNotIn(f'PASS {impl}',run.stdout)
                self.program(impl,f'{impl} checksum 7.000000\n')

    def test_parallel_output_requires_exact_tag_and_one_line(self):
        for impl in ['openmp','cuda']:
            for output in ['wrong checksum 7.000000\n',
                           f'{impl} checksum 7.000000\n\n']:
                with self.subTest(impl=impl,output=output):
                    self.program(impl,output)
                    run = self.check()
                    self.assertNotEqual(run.returncode,0)
                    self.assertIn(f'FAIL {impl}',run.stdout)
            self.program(impl,f'{impl} checksum 7.000000\n')

    def test_check_preserves_final_benchmark_csv(self):
        before = self.course.read_bytes()
        run = self.check(strict=1)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)
        self.assertEqual(self.course.read_bytes(),before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
