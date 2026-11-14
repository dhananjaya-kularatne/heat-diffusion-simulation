#!/usr/bin/env python3
"""Check complete heat grids against an independent Python flux update.

Run from the repository: python3 tests/test_serial.py
Uses only Python's standard library and the existing C compiler.
Builds and runs in a temporary directory so it does not alter benchmark CSVs.
"""
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "serial" / "main.c"


def reference(grid, steps):
    """A nested-list Laplacian implementation, including fixed boundaries."""
    cur = [row[:] for row in grid]
    for _ in range(steps):
        nxt = [row[:] for row in cur]
        for r in range(1, len(cur) - 1):
            for c in range(1, len(cur[0]) - 1):
                laplacian = sum((cur[r-1][c], cur[r+1][c],
                                 cur[r][c-1], cur[r][c+1])) - 4 * cur[r][c]
                nxt[r][c] = cur[r][c] + laplacian / 8
        cur = nxt
    return cur


class SerialHeatTests(unittest.TestCase):
    source = SOURCE
    tag = "serial"
    extra_flags = []
    extra_evolve_arguments = ""
    runtime_env = {}

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix=f"se3082-{cls.tag}-")
        cls.work = Path(cls.temp.name)
        cls.cli = cls.work / cls.tag
        cls.env = os.environ.copy()
        cls.env.update(cls.runtime_env)
        cls.runner = cls.work / "grid_runner"
        compiler = shlex.split(os.environ.get("CC", "cc"))
        flags = ["-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O2",
                 "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"] + cls.extra_flags
        subprocess.run(compiler + flags + [str(cls.source), "-lm", "-o", str(cls.cli)],
                       check=True)
        # Include the implementation privately to inspect every output cell;
        # the production CLI and its one-line checksum format stay unchanged.
        wrapper = cls.work / "grid_runner.c"
        wrapper.write_text('''#define main template_cli_main
#include "SOURCE_PATH"
#undef main
int main(void) {
    size_t rows, cols;
    unsigned steps;
    if (scanf("%zu %zu %u", &rows, &cols, &steps) != 3) return 2;
    size_t count = (rows + 2) * (cols + 2);
    double *a = calloc(count, sizeof(double));
    double *b = calloc(count, sizeof(double));
    if (!a || !b) { free(a); free(b); return 3; }
    for (size_t i = 0; i < count; ++i) {
        if (scanf("%lf", &a[i]) != 1) { free(a); free(b); return 4; }
        b[i] = a[i];
    }
    double *final = heat_evolve(a, b, rows, cols, stepsEVOLVE_EXTRA);
    for (size_t i = 0; i < count; ++i) printf("%.17g\\n", final[i]);
    free(a); free(b);
    return 0;
}
'''.replace("SOURCE_PATH", cls.source.as_posix()).replace("EVOLVE_EXTRA", cls.extra_evolve_arguments), encoding="utf-8")
        subprocess.run(compiler + flags + [str(wrapper), "-lm", "-o", str(cls.runner)],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_grid(self, grid, steps):
        rows, cols = len(grid) - 2, len(grid[0]) - 2
        data = f"{rows} {cols} {steps}\n" + " ".join(
            str(value) for row in grid for value in row)
        result = subprocess.run([str(self.runner)], input=data, text=True,
                                capture_output=True, check=True, cwd=self.work, env=self.env, timeout=30)
        values = list(map(float, result.stdout.split()))
        self.assertEqual(len(values), (rows + 2) * (cols + 2))
        return [values[r*(cols+2):(r+1)*(cols+2)] for r in range(rows+2)]

    def test_hand_calculated_single_cell(self):
        grid = [[0., 0., 0.], [0., 8., 0.], [0., 0., 0.]]
        self.assertEqual(self.run_grid(grid, 1),
                         [[0., 0., 0.], [0., 4., 0.], [0., 0., 0.]])

    def test_complete_grids_and_fixed_boundaries(self):
        for rows, cols in [(1, 1), (1, 7), (2, 3), (3, 2), (5, 7)]:
            grid = [[float((r*11 + c*3) % 17) + 0.25
                     for c in range(cols+2)] for r in range(rows+2)]
            for steps in [0, 1, 2, 3, 100]:
                with self.subTest(rows=rows, cols=cols, steps=steps):
                    actual = self.run_grid(grid, steps)
                    expected = reference(grid, steps)
                    for r in range(rows+2):
                        for c in range(cols+2):
                            self.assertTrue(math.isclose(actual[r][c], expected[r][c],
                                                        rel_tol=1e-12, abs_tol=1e-12),
                                            (r, c, actual[r][c], expected[r][c]))
                    self.assertEqual(actual[0], grid[0])
                    self.assertEqual(actual[-1], grid[-1])
                    for r in range(rows+2):
                        self.assertEqual(actual[r][0], grid[r][0])
                        self.assertEqual(actual[r][-1], grid[r][-1])

    def test_cli_shape_initialization_and_checksum(self):
        for n in [1, 2, 6, 12, 49, 97, 1024]:
            with self.subTest(n=n):
                rows = math.isqrt(n)
                while n % rows:
                    rows -= 1
                cols = n // rows
                grid = [[0.] * (cols+2) for _ in range(rows+2)]
                for index in range(n):
                    grid[1+index//cols][1+index%cols] = float(index % 100)
                final = reference(grid, 100)
                expected = sum(value for row in final[1:-1] for value in row[1:-1])
                run = subprocess.run([str(self.cli), str(n)], text=True,
                                     capture_output=True, check=True, cwd=self.work, env=self.env, timeout=30)
                words = run.stdout.split()
                self.assertEqual(words[:2], [self.tag, "checksum"])
                self.assertEqual(len(words), 3)
                self.assertEqual(len(run.stdout.splitlines()), 1)
                self.assertLessEqual(abs(float(words[2])-expected), 0.5001e-6)

    def test_invalid_inputs_fail_without_checksum(self):
        for args in [["0"], ["-1"], ["abc"], ["12xyz"], [""],
                     ["999999999999999999999999999999"], ["4", "extra"]]:
            with self.subTest(args=args):
                run = subprocess.run([str(self.cli)] + args, text=True,
                                     capture_output=True, cwd=self.work, env=self.env, timeout=30)
                self.assertNotEqual(run.returncode, 0)
                self.assertEqual(run.stdout, "")
                self.assertTrue(run.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
