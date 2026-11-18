#!/usr/bin/env python3
"""MPI integration tests; all builds and runs use temporary files.

Run: python3 tests/test_mpi.py
MPICC, CC, MPIEXEC and MPIEXEC_FLAGS can override local toolchain commands.
"""
import csv
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def mpi_launcher():
    launcher = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
    if "MPIEXEC_FLAGS" in os.environ:
        launcher += shlex.split(os.environ["MPIEXEC_FLAGS"])
    else:
        version = subprocess.run(launcher + ["--version"], text=True,
                                 capture_output=True, timeout=10)
        version_text = (version.stdout + version.stderr).lower()
        if any(name in version_text for name in ("open mpi", "openrte", "prrte")):
            launcher += ["--oversubscribe"]
    return launcher


class MPIBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="se3082-mpi-")
        cls.work = Path(cls.temp.name)
        cls.serial = cls.work / "serial"
        cls.mpi = cls.work / "mpi"
        flags = ["-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O2",
                 "-Wall", "-Wextra", "-Werror"]
        for compiler, source, output in [
            ("CC", "serial", cls.serial), ("MPICC", "mpi", cls.mpi)
        ]:
            command = shlex.split(os.environ.get(compiler, "cc" if compiler == "CC" else "mpicc"))
            subprocess.run(command + flags + [str(ROOT / "src" / source / "main.c"),
                                              "-lm", "-o", str(output)], check=True)
        cls.launcher = mpi_launcher()

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def serial_checksum(self, n):
        run = subprocess.run([str(self.serial), str(n)], text=True,
                             capture_output=True, check=True, cwd=self.work, timeout=30)
        return run.stdout.split()[2]

    def run_mpi(self, processes, args, cwd=None):
        return subprocess.run(self.launcher + ["-n", str(processes), str(self.mpi)] + args,
                              text=True, capture_output=True, cwd=cwd or self.work, timeout=30)

    def assert_result(self, n, processes, expected):
        run = self.run_mpi(processes, [str(n)])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, f"mpi checksum {expected}\n")
        self.assertIn(f"procs={processes} ", run.stderr)
        return run

    def test_serial_agreement_at_all_required_process_counts(self):
        for n in [1, 97, 1024, 1023, 200000, 1000000]:
            expected = self.serial_checksum(n)
            for processes in [1, 2, 4, 8, 16]:
                with self.subTest(n=n, processes=processes):
                    self.assert_result(n, processes, expected)

    def test_more_processes_than_interior_rows(self):
        for n, active in [(1, 1), (97, 1), (6, 2), (12, 3)]:
            expected = self.serial_checksum(n)
            for processes in [8, 16]:
                with self.subTest(n=n, processes=processes):
                    run = self.assert_result(n, processes, expected)
                    self.assertIn(f"active={active} ", run.stderr)

    def test_rank_zero_writes_one_finite_timing_record(self):
        with tempfile.TemporaryDirectory(prefix="se3082-mpi-csv-") as directory:
            work = Path(directory)
            (work / "results").mkdir()
            run = self.run_mpi(4, ["1023"], cwd=work)
            self.assertEqual(run.returncode, 0, run.stderr)
            with (work / "results" / "timings.csv").open(newline="") as stream:
                records = list(csv.reader(stream))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0][:3], ["mpi", "4", "1023"])
            self.assertEqual(len(records[0]), 4)
            elapsed = float(records[0][3])
            self.assertTrue(math.isfinite(elapsed))
            self.assertGreaterEqual(elapsed, 0.0)

    def test_invalid_inputs_exit_without_checksum_or_hang(self):
        for args in [["0"], ["-1"], ["12xyz"], ["1024", "extra"],
                     ["999999999999999999999999999"], ["2147483648"]]:
            with self.subTest(args=args):
                run = self.run_mpi(2, args)
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertTrue(run.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
