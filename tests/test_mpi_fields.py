#!/usr/bin/env python3
"""Compare every MPI cell with the independent Python heat reference.

The test runner batches all fields in one MPI launch per process count.
Only rank zero reads test data; no production CLI or output format is changed.
"""
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

from test_mpi import mpi_launcher
from test_serial import reference

ROOT = Path(__file__).resolve().parents[1]

RUNNER = r'''#define main production_cli_main
#include "SOURCE_PATH"
#undef main

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 3;
    MPI_REQUIRE(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    int rank, ranks;
    MPI_REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks));
    FILE *input = NULL;
    unsigned cases = 0;
    if (rank == 0) {
        input = fopen(argv[1], "r");
        if (!input || fscanf(input, "%u", &cases) != 1)
            mpi_fail("invalid field-test input");
    }
    MPI_REQUIRE(MPI_Bcast(&cases, 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD));

    for (unsigned test = 0; test < cases; ++test) {
        int dimensions[3] = {0, 0, 0};
        if (rank == 0 && fscanf(input, "%d %d %d", &dimensions[0],
                               &dimensions[1], &dimensions[2]) != 3)
            mpi_fail("invalid field-test dimensions");
        MPI_REQUIRE(MPI_Bcast(dimensions, 3, MPI_INT, 0, MPI_COMM_WORLD));
        if (dimensions[0] <= 0 || dimensions[1] <= 0 || dimensions[2] < 0)
            mpi_fail("nonpositive field-test dimensions");
        size_t rows = (size_t)dimensions[0], cols = (size_t)dimensions[1];
        size_t stride = cols + 2;
        if (stride > INT_MAX || rows + 2 > INT_MAX / stride)
            mpi_fail("field-test grid exceeds MPI integer counts");
        size_t cells = (rows + 2) * stride;
        double *global = (double *)mpi_calloc(cells, sizeof(double));
        if (rank == 0) {
            for (size_t i = 0; i < cells; ++i)
                if (fscanf(input, "%lf", &global[i]) != 1)
                    mpi_fail("invalid field-test cell");
        }
        MPI_REQUIRE(MPI_Bcast(global, (int)cells, MPI_DOUBLE, 0, MPI_COMM_WORLD));

        int active_ranks = rows < (size_t)ranks ? (int)rows : ranks;
        MPI_Comm active;
        MPI_REQUIRE(MPI_Comm_split(MPI_COMM_WORLD,
                    rank < active_ranks ? 0 : MPI_UNDEFINED, rank, &active));
        if (active != MPI_COMM_NULL) {
            size_t local_rows, offset;
            row_partition(rows, active_ranks, rank, &local_rows, &offset);
            size_t local_cells = (local_rows + 2) * stride;
            double *a = (double *)mpi_calloc(local_cells, sizeof(double));
            double *b = (double *)mpi_calloc(local_cells, sizeof(double));
            for (size_t i = 0; i < local_cells; ++i)
                a[i] = b[i] = global[offset * stride + i];

            double *final = heat_evolve(a, b, local_rows, cols,
                                       (unsigned)dimensions[2], active);
            int *counts = NULL, *displacements = NULL;
            if (rank == 0) {
                counts = (int *)mpi_calloc((size_t)active_ranks, sizeof(int));
                displacements = (int *)mpi_calloc((size_t)active_ranks, sizeof(int));
                for (int k = 0; k < active_ranks; ++k) {
                    size_t owned, start;
                    row_partition(rows, active_ranks, k, &owned, &start);
                    counts[k] = (int)(owned * stride);
                    displacements[k] = (int)((start + 1) * stride);
                }
            }
            MPI_REQUIRE(MPI_Gatherv(final + stride, (int)(local_rows * stride),
                        MPI_DOUBLE, global, counts, displacements, MPI_DOUBLE, 0, active));
            free(counts); free(displacements);
            free(a); free(b);
            MPI_REQUIRE(MPI_Comm_free(&active));
        }
        if (rank == 0) {
            printf("CASE %u %zu %zu\n", test, rows, cols);
            for (size_t i = 0; i < cells; ++i) printf("%.17g ", global[i]);
            printf("\n");
        }
        free(global);
    }
    if (input) fclose(input);
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 4;
}
'''


class MPIFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="se3082-mpi-fields-")
        cls.work = Path(cls.temp.name)
        cls.runner = cls.work / "field_runner"
        source = cls.work / "field_runner.c"
        source.write_text(RUNNER.replace("SOURCE_PATH", (
            ROOT / "src" / "mpi" / "main.c").as_posix()), encoding="utf-8")
        compiler = shlex.split(os.environ.get("MPICC", "mpicc"))
        subprocess.run(compiler + ["-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O2",
                       "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
                       str(source), "-lm", "-o", str(cls.runner)], check=True)
        cls.launcher = mpi_launcher()
        cls.cases = []
        for rows, cols in [(1, 1), (1, 7), (2, 3), (3, 2), (5, 7), (17, 19)]:
            grid = [[float((r * 11 + c * 3) % 17) + 0.25
                     for c in range(cols + 2)] for r in range(rows + 2)]
            for steps in [0, 1, 2, 3, 100]:
                cls.cases.append((rows, cols, steps, grid, reference(grid, steps)))
        # Independent hand calculation: an isolated value 8 becomes 4 in one step.
        cls.cases.append((1, 1, 1,
                          [[0., 0., 0.], [0., 8., 0.], [0., 0., 0.]],
                          [[0., 0., 0.], [0., 4., 0.], [0., 0., 0.]]))
        cls.data = cls.work / "fields.txt"
        text = [str(len(cls.cases))]
        for rows, cols, steps, grid, _ in cls.cases:
            text.append(f"{rows} {cols} {steps}")
            text.append(" ".join(str(value) for row in grid for value in row))
        cls.data.write_text("\n".join(text) + "\n", encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_every_cell_and_fixed_boundary_at_all_process_counts(self):
        for processes in [1, 2, 4, 8, 16]:
            with self.subTest(processes=processes):
                run = subprocess.run(self.launcher + ["-n", str(processes),
                                     str(self.runner), str(self.data)], text=True,
                                     capture_output=True, cwd=self.work, timeout=60)
                self.assertEqual(run.returncode, 0, run.stderr)
                lines = run.stdout.splitlines()
                self.assertEqual(len(lines), 2 * len(self.cases))
                for k, (rows, cols, steps, initial, expected) in enumerate(self.cases):
                    with self.subTest(processes=processes, rows=rows, cols=cols, steps=steps):
                        self.assertEqual(lines[2*k], f"CASE {k} {rows} {cols}")
                        actual = list(map(float, lines[2*k+1].split()))
                        self.assertEqual(len(actual), (rows + 2) * (cols + 2))
                        for r in range(rows + 2):
                            for c in range(cols + 2):
                                value = actual[r * (cols + 2) + c]
                                self.assertTrue(math.isclose(value, expected[r][c],
                                                rel_tol=1e-12, abs_tol=1e-12),
                                                (processes, rows, cols, steps, r, c,
                                                 value, expected[r][c]))
                                if r in (0, rows+1) or c in (0, cols+1):
                                    self.assertEqual(value, initial[r][c])


if __name__ == "__main__":
    unittest.main(verbosity=2)
