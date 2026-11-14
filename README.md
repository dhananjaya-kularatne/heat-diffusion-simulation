# SE3082 Assignment 03 - 2-D Heat Diffusion

| Field | Value |
|---|---|
| Student ID | IT24103431 |
| Name | Kularatne R.A.D |
| Project category | 1 - Physics Simulation and Computational Modelling |
| Project name | 2-D Heat Diffusion Using a Jacobi Stencil |

## Project status

The algorithm is approved, as confirmed by the student on 14 November 2026. The serial baseline is implemented and tested. The approval reply did not explicitly specify a benchmark size. The OpenMP solver is implemented and validated; MPI and CUDA still contain the supplied template code.

## Serial model

The input n is the exact number of interior grid cells. The largest factor of n no greater than sqrt(n) gives the row count; columns equal n/rows. For example, n=1024 gives a 32 x 32 interior, n=200000 gives 400 x 500, and n=1000000 gives 1000 x 1000. Prime counts give a one-row interior.

The model uses double precision, 100 time steps, fixed zero-valued boundaries, and initial interior temperatures equal to global row-major index modulo 100. Two buffers separate successive time steps. The update uses a dimensionless diffusion coefficient of 0.125. The checksum is accumulated in row-major order. Mathematical and technical references are listed in PROPOSAL.md.

## Build and run

The project uses the supplied Makefile. The verified environment is Ubuntu 24.04.3 LTS under WSL 2, GCC 13.3.0 and GNU Make 4.3.

```bash
make serial
./build/serial 1024
```

Expected serial result:

```text
serial checksum 30791.036858
```

Other Makefile targets are:

```bash
make openmp
make mpi
make cuda
make all
```

OpenMP requires compiler OpenMP support, MPI requires mpicc, and CUDA requires nvcc and a compatible NVIDIA GPU. CUDA_ARCH can be overridden for the target GPU, for example make cuda CUDA_ARCH=sm_75. The course marking platform is ARM64; source code uses portable C and avoids x86-specific intrinsics.

## Validation

```bash
python3 tests/test_serial.py
python3 tests/test_openmp.py
```

The serial test suite checks complete fields against a separate Python reference, a hand-calculated cell, fixed boundaries, zero/odd/even iteration counts, square and non-square inputs, initialization, checksum output and invalid-input rejection. All four test groups passed. Test binaries run in temporary directories and do not append to the benchmark CSV.

The supplied cross-implementation check is:

```bash
make check
```

The supplied checker passes for the built serial and OpenMP executables at n=200000. MPI and CUDA are not yet validated, so full cross-implementation correctness is incomplete.

## OpenMP implementation

```bash
make openmp
OMP_NUM_THREADS=4 ./build/openmp 1024
```

Expected output: openmp checksum 30791.036858.

One persistent team updates statically assigned row ranges. The worksharing-loop barrier completes all writes before a single thread swaps the buffers; the single-region barrier makes the new pointers visible before the next step. Initialization and the row-major checksum remain serial. The reported configuration records the actual team size, including when runtime limits reduce the requested count.

All 22 OpenMP tests passed. Coverage includes full-field reference checks at 1, 2, 4, 8 and 16 threads; odd/even step counts; non-square and prime inputs; invalid inputs; exact serial-checksum agreement through n=1000000; and actual-team reporting under a thread limit. These checks are correctness verification, not a performance evaluation.

## Performance evaluation

```bash
bash bench/run_benchmarks.sh
python3 bench/plot_results.py
```

The proposed benchmark workload is n=4000000 interior cells (2000 x 2000), with 100 time steps, subject to coordinator confirmation. The supplied Makefile and benchmark script have different default sizes.

The serial timing interval includes shape selection, allocation, initialization, stencil updates, checksum accumulation and deallocation. Full performance measurements and comparative graphs have not yet been collected.

## Submission files

Student information is recorded in STUDENT.md, the algorithm proposal in PROPOSAL.md, development sessions in DEVLOG.md, and AI assistance in AI_USAGE.md. Source code is under src/. Final benchmark data and graphs belong in results/, and the report belongs in docs/.
