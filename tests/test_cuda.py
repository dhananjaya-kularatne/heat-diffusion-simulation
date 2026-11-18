#!/usr/bin/env python3
"""Validate the CUDA solver on an NVIDIA GPU; requires nvcc and a C compiler.

Uses temporary files so correctness checks do not become benchmark samples.
CUDA_ARCH overrides the compiler target (for example sm_75 for a Tesla T4).
"""
import csv
import math
import os
from pathlib import Path
import shlex
import shutil
import re
import subprocess
import tempfile
import unittest

from test_serial import reference

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [32, 64, 128, 256, 512, 1024]

RUNNER = r'''#define main production_cli_main
#include "SOURCE_PATH"
#undef main

int main(void) {
    unsigned cases;
    if (scanf("%u", &cases) != 1) return 2;
    int device_id;
    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
    for (unsigned test = 0; test < cases; ++test) {
        size_t rows, cols;
        unsigned steps;
        int block;
        if (scanf("%zu %zu %u %d", &rows, &cols, &steps, &block) != 4) return 3;
        const size_t cells = (rows + 2) * (cols + 2);
        const size_t bytes = cells * sizeof(double);
        double *host = (double *)malloc(bytes);
        if (!host) return 4;
        for (size_t i = 0; i < cells; ++i)
            if (scanf("%lf", &host[i]) != 1) return 5;
        double *first, *second;
        CUDA_CHECK(cudaMalloc((void **)&first, bytes));
        CUDA_CHECK(cudaMalloc((void **)&second, bytes));
        CUDA_CHECK(cudaMemcpy(first, host, bytes, cudaMemcpyHostToDevice));
        /* Custom nonzero boundaries must be initialized in both buffers. */
        CUDA_CHECK(cudaMemcpy(second, host, bytes, cudaMemcpyHostToDevice));
        const HeatLaunch launch = heat_launch(rows, cols, block, &device);
        const double *final = heat_evolve(first, second, rows, cols, steps, launch);
        CUDA_CHECK(cudaMemcpy(host, final, bytes, cudaMemcpyDeviceToHost));
        printf("CASE %u %zu %zu\n", test, rows, cols);
        for (size_t i = 0; i < cells; ++i) printf("%.17g ", host[i]);
        printf("\n");
        CUDA_CHECK(cudaFree(first));
        CUDA_CHECK(cudaFree(second));
        free(host);
    }
    return 0;
}
'''


class CUDAHeatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shlex.split(os.environ.get("NVCC", "nvcc"))
        if not compiler or not shutil.which(compiler[0]):
            raise RuntimeError("nvcc is required; no CUDA validation was performed")
        cls.temp = tempfile.TemporaryDirectory(prefix="se3082-cuda-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        cls.cli = cls.work / "cuda"
        cls.serial = cls.work / "serial"
        cls.runner = cls.work / "field_runner"
        arch = os.environ.get("CUDA_ARCH", "native")
        flags = ["-std=c++14", "-O2", "--fmad=false", f"-arch={arch}",
                 "-Xcompiler=-Wall,-Wextra,-Werror"]
        cls.variant = os.environ.get("CUDA_KERNEL", "global")
        if cls.variant not in ("global", "tiled"):
            raise ValueError("CUDA_KERNEL must be global or tiled")
        if cls.variant == "tiled":
            flags.append("-DHEAT_CUDA_TILED=1")
        source = ROOT / "src" / "cuda" / "main.cu"
        subprocess.run(compiler + flags + [str(source), "-o", str(cls.cli)], check=True)
        wrapper = cls.work / "field_runner.cu"
        wrapper.write_text(RUNNER.replace("SOURCE_PATH", source.as_posix()),
                           encoding="utf-8")
        subprocess.run(compiler + flags + [str(wrapper), "-o", str(cls.runner)],
                       check=True)
        host_compiler = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run(host_compiler + ["-std=c11", "-D_POSIX_C_SOURCE=200809L",
                       "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                       str(ROOT / "src" / "serial" / "main.c"), "-lm",
                       "-o", str(cls.serial)], check=True)
        probe = subprocess.run([str(cls.cli), "1"], cwd=cls.work, text=True,
                               capture_output=True, timeout=60)
        if probe.returncode != 0:
            raise RuntimeError("CUDA executable could not run; GPU validation failed:\n"
                               + probe.stderr)

    def run_cli(self, args, cwd=None):
        return subprocess.run([str(self.cli)] + args, text=True, capture_output=True,
                              cwd=cwd or self.work, timeout=60)

    def test_complete_fields_and_fixed_boundaries(self):
        cases = []
        for rows, cols in [(1, 1), (1, 97), (2, 3), (3, 2), (17, 19), (33, 35)]:
            initial = [[float((r*11 + c*3) % 17) + 0.25
                        for c in range(cols+2)] for r in range(rows+2)]
            for steps in [0, 1, 2, 3, 100]:
                cases.append((rows, cols, steps, initial, reference(initial, steps)))
        cases.append((1, 1, 1, [[0., 0., 0.], [0., 8., 0.], [0., 0., 0.]],
                      [[0., 0., 0.], [0., 4., 0.], [0., 0., 0.]]))
        batch = [(block, case) for block in BLOCKS for case in cases]
        data = [str(len(batch))]
        for block, (rows, cols, steps, initial, _) in batch:
            data.append(f"{rows} {cols} {steps} {block}")
            data.append(" ".join(str(v) for row in initial for v in row))
        run = subprocess.run([str(self.runner)], input="\n".join(data) + "\n",
                             text=True, capture_output=True, cwd=self.work, timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        lines = run.stdout.splitlines()
        self.assertEqual(len(lines), 2 * len(batch))
        for k, (block, (rows, cols, steps, initial, expected)) in enumerate(batch):
            with self.subTest(block=block, rows=rows, cols=cols, steps=steps):
                self.assertEqual(lines[2*k], f"CASE {k} {rows} {cols}")
                actual = list(map(float, lines[2*k+1].split()))
                self.assertEqual(len(actual), (rows+2) * (cols+2))
                for r in range(rows+2):
                    for c in range(cols+2):
                        value = actual[r*(cols+2)+c]
                        self.assertTrue(math.isclose(value, expected[r][c],
                                                    rel_tol=1e-12, abs_tol=1e-12),
                                        (block, rows, cols, steps, r, c,
                                         value, expected[r][c]))
                        if r in (0, rows+1) or c in (0, cols+1):
                            self.assertEqual(value, initial[r][c])

    def test_exact_serial_checksums_at_all_block_sizes(self):
        for n in [1, 6, 49, 97, 1023, 1024, 200000, 1000000]:
            serial = subprocess.run([str(self.serial), str(n)], text=True,
                                    capture_output=True, check=True,
                                    cwd=self.work, timeout=60)
            expected = serial.stdout.replace("serial checksum", "cuda checksum")
            for block in BLOCKS:
                with self.subTest(n=n, block=block):
                    run = self.run_cli([str(n), str(block)])
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout, expected)

    def test_default_problem_and_block_size(self):
        default = self.run_cli([])
        explicit = self.run_cli(["1000000", "256"])
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(default.stdout, explicit.stdout)
        self.assertIn("block=256 (32x8)", default.stderr)

    def test_invalid_inputs_fail_without_checksum(self):
        invalid = [["0"], ["-1"], ["abc"], ["12xyz"], [""],
                   ["999999999999999999999999999999"], ["4", "32", "extra"]]
        invalid += [["1024", block] for block in
                    ["0", "-32", "1", "31", "33", "1025", "2048", "abc", "64x", "",
                     "999999999999999999999999999999"]]
        for args in invalid:
            with self.subTest(args=args):
                run = self.run_cli(args)
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertTrue(run.stderr)

    def test_one_finite_timing_record(self):
        with tempfile.TemporaryDirectory(dir=self.work) as folder:
            work = Path(folder)
            (work / "results").mkdir()
            run = self.run_cli(["1024", "128"], cwd=work)
            self.assertEqual(run.returncode, 0, run.stderr)
            with (work / "results" / "timings.csv").open(newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 1)
            tag = "cuda_tiled" if self.variant == "tiled" else "cuda"
            self.assertEqual(rows[0][:3], [tag, "128", "1024"])
            self.assertEqual(len(rows[0]), 4)
            seconds = float(rows[0][3])
            self.assertTrue(math.isfinite(seconds))
            self.assertGreaterEqual(seconds, 0.0)

    def test_device_profile_preserves_answer(self):
        plain = self.run_cli(["1024", "128"])
        env = os.environ.copy()
        env["HEAT_CUDA_PROFILE"] = "1"
        run = subprocess.run([str(self.cli), "1024", "128"], text=True,
                             capture_output=True, cwd=self.work, env=env, timeout=60)
        self.assertEqual(plain.returncode, 0, plain.stderr)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout, plain.stdout)
        self.assertIn(f"kernel={self.variant}", run.stderr)
        event = re.search(r"^cuda_profile kernel_seconds=([0-9.eE+-]+)$",
                          run.stderr, re.MULTILINE)
        self.assertIsNotNone(event, run.stderr)
        seconds = float(event.group(1))
        self.assertTrue(math.isfinite(seconds))
        self.assertGreater(seconds, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
