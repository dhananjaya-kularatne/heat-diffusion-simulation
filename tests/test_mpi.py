#!/usr/bin/env python3
"""MPI baseline integration tests; all builds and runs use temporary files.

Run: python3 tests/test_mpi.py
MPICC, CC, MPIEXEC and MPIEXEC_FLAGS can override local toolchain commands.
"""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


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
        cls.launcher = shlex.split(os.environ.get("MPIEXEC", "mpirun"))
        if "MPIEXEC_FLAGS" in os.environ:
            cls.launcher += shlex.split(os.environ["MPIEXEC_FLAGS"])
        else:
            version = subprocess.run(cls.launcher + ["--version"], text=True,
                                     capture_output=True, timeout=10)
            if "open mpi" in (version.stdout + version.stderr).lower():
                cls.launcher += ["--oversubscribe"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def serial_checksum(self, n):
        run = subprocess.run([str(self.serial), str(n)], text=True,
                             capture_output=True, check=True, cwd=self.work, timeout=30)
        return run.stdout.split()[2]

    def run_mpi(self, processes, args):
        return subprocess.run(self.launcher + ["-n", str(processes), str(self.mpi)] + args,
                              text=True, capture_output=True, cwd=self.work, timeout=30)

    def assert_result(self, n, processes, expected):
        run = self.run_mpi(processes, [str(n)])
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, f"mpi checksum {expected}\n")
        self.assertIn(f"procs={processes} ", run.stderr)
        return run

    def test_serial_agreement_at_one_two_four_processes(self):
        for n in [1024, 1023, 200000]:
            expected = self.serial_checksum(n)
            for processes in [1, 2, 4]:
                with self.subTest(n=n, processes=processes):
                    self.assert_result(n, processes, expected)

    def test_more_processes_than_interior_rows(self):
        for n in [1, 97]:
            with self.subTest(n=n):
                run = self.assert_result(n, 4, self.serial_checksum(n))
                self.assertIn("active=1 ", run.stderr)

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
