#!/usr/bin/env python3
"""OpenMP full-field reference checks and exact serial-checksum comparisons.

Run: python3 tests/test_openmp.py
All executables and runs use temporary directories, keeping benchmark CSVs clean.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import test_serial as serial_reference

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "openmp" / "main.c"

# Reuse the independent flux reference and all edge cases at every required
# thread count. Only the implementation, build flags and execution environment
# change; both implementations are checked against the same reference fields.
for count in [1, 2, 4, 8, 16]:
    name = f"OpenMP{count}Threads"
    globals()[name] = type(name, (serial_reference.SerialHeatTests,), {
        "source": SOURCE,
        "tag": "openmp",
        "extra_flags": ["-fopenmp"],
        "extra_evolve_arguments": ", NULL",
        "runtime_env": {"OMP_NUM_THREADS": str(count), "OMP_DYNAMIC": "FALSE",
                        "OMP_THREAD_LIMIT": str(count)},
    })


class OpenMPSerialAgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="se3082-openmp-cli-")
        cls.work = Path(cls.temp.name)
        cls.serial = cls.work / "serial"
        cls.openmp = cls.work / "openmp"
        compiler = shlex.split(os.environ.get("CC", "cc"))
        # Match production optimization settings, in addition to the stricter
        # reference-test builds inherited above.
        for source, target, flags in [
            (ROOT / "src" / "serial" / "main.c", cls.serial, []),
            (SOURCE, cls.openmp, ["-fopenmp"]),
        ]:
            subprocess.run(compiler + ["-O2", "-Wall", "-Wextra", "-Werror"]
                           + flags + [str(source), "-lm", "-o", str(target)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def environment(self, count, limit=None):
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS=str(count), OMP_DYNAMIC="FALSE",
                   OMP_THREAD_LIMIT=str(limit if limit is not None else count))
        return env

    def test_exact_checksum_and_actual_team_across_thread_counts(self):
        # Includes a prime, an uneven row partition, the marking smoke size,
        # and a larger square. Results are not recorded as benchmark samples.
        for n in [1, 97, 1024, 1023, 200000, 1000000]:
            expected = subprocess.run([str(self.serial), str(n)], text=True,
                                      capture_output=True, check=True,
                                      cwd=self.work).stdout.split()[2]
            for count in [1, 2, 4, 8, 16]:
                with self.subTest(n=n, threads=count):
                    run = subprocess.run([str(self.openmp), str(n)], text=True,
                                         capture_output=True, check=True,
                                         env=self.environment(count), cwd=self.work,
                                         timeout=30)
                    self.assertEqual(run.stdout.split(), ["openmp", "checksum", expected])
                    self.assertIn(f"threads={count} ", run.stderr)

    def test_reports_actual_team_when_runtime_limits_threads(self):
        run = subprocess.run([str(self.openmp), "1024"], text=True,
                             capture_output=True, check=True, cwd=self.work,
                             env=self.environment(16, limit=2), timeout=30)
        self.assertIn("threads=2 ", run.stderr)
        self.assertEqual(run.stdout, "openmp checksum 30791.036858\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
