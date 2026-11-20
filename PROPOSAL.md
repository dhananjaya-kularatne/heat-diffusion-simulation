# Phase 1 - Algorithm Proposal

Due: **17 November 2026**. Submitted by email: **11 November 2026**. Status: **approved** (student confirmed the lecturer's reply, "APPROVE", on 14 November 2026).

| Field | Value |
|---|---|
| Student name | Kularatne R.A.D |
| Student number | IT24103431 |
| Selected digit | 1: reading right to left selects the final digit immediately |
| Assigned domain | 1 - Physics Simulation and Computational Modelling |
| Issued repository | https://github.com/se3082-july/se3082-a3-IT24103431 |

## a) Title of the algorithm

**Parallel 2-D Heat Diffusion Using a Jacobi Stencil**

## b) Problem domain and assigned problem size

Domain 1 - Physics Simulation and Computational Modelling.

The submitted proposal specified n=4,000,000 interior cells (2000 x 2000) and 100 time steps. The lecturer replied "APPROVE" without separately stating a numeric size; all performance evaluation uses that proposed workload. The template's Makefile and benchmark harness have different defaults, so evaluation commands specify n explicitly.

The serial baseline accepts an exact positive interior-cell count n. The row count is the largest factor of n no greater than sqrt(n); columns equal n/rows. Thus n=1024 gives 32 x 32, n=200000 gives 400 x 500, and prime n gives a one-row interior. Each rectangle also has a one-cell fixed boundary on every side. Performance experiments will use the same approved n, dimensions, initialization and iteration count for every technology.

## c) Description (200-300 words)

This project simulates heat diffusion across a two-dimensional rectangular plate using an explicit finite-difference method with Jacobi-style updates [1]. The plate contains a deterministic initial temperature distribution and fixed zero-temperature boundary cells. Each interior cell is updated from its current temperature and its four immediate neighbours. A dimensionless diffusion coefficient of 0.125 and 100 time steps define a stable, repeatable workload for every implementation.

The serial C implementation stores the current and next temperature fields in two contiguous, double-precision arrays. It reads exclusively from the current field while writing the next field, then exchanges the buffers after completing each time step. The input n specifies the exact number of interior cells; an integer factorisation selects the closest-to-square rectangular dimensions. This supports both square and non-square problem sizes without changing the supplied command-line interface. The repeated stencil updates dominate runtime, requiring O(Tn) work for T time steps and O(n) storage. Initialization, allocation, checksum calculation and deallocation remain inside the template's timed interval.

Parallelization is possible because different interior cells within one time step write distinct locations and read only the preceding field. OpenMP will share rows among CPU threads, MPI will distribute row ranges and exchange neighbouring halo rows, and CUDA will map cells to GPU threads. Dependencies between time steps introduce synchronization and communication costs, enabling analysis of bandwidth limits, load balance and scalability. Correctness will be established against the serial baseline using identical initialization, dimensions, boundaries, arithmetic order and iteration counts, with additional small-grid reference tests.

## d) Serial implementation

Source: [src/serial/main.c](src/serial/main.c). Reference tests: [tests/test_serial.py](tests/test_serial.py).

The serial source implements the proposed 2-D solver. AI assistance is declared in AI_USAGE.md. The supplied common.h helpers, Makefile, stdout checksum format and timing interface are retained. Double buffers preserve the old time step and both buffers have zero-valued physical boundaries. Interior values start at global row-major index modulo 100. For equal grid spacing, the update is:

```text
next[r,c] = 0.5*cur[r,c]
          + 0.125*(cur[r-1,c] + cur[r+1,c] + cur[r,c-1] + cur[r,c+1])
```

This corresponds to diffusivity*dt/dx^2 = 0.125 for dx=dy, below the explicit two-dimensional limit of 0.25 [1]. The checksum is summed in a fixed row-major order. Invalid, nonpositive and out-of-range inputs are rejected, and allocation sizes are checked for overflow.

Verification on 11 November 2026, Ubuntu 24.04.3 LTS under WSL 2, GCC 13.3.0:

```bash
python3 tests/test_serial.py
make serial
./build/serial 1024
# serial checksum 30791.036858
./build/serial 200000
# serial checksum 9589310.345386
```

All four test groups passed: a hand-calculated single-cell case; full-grid reference comparisons including boundaries and zero/odd/even time steps; end-to-end initialization, shape and checksum checks; and invalid-input rejection. Test builds use -Wall -Wextra -Werror. These initial runs establish serial correctness rather than performance. Subsequent status on 20 November: OpenMP, MPI and both CUDA variants are implemented and tested. All four versions passed together on Colab at n=200000 and n=4000000 with no skips. MPI field validation covers 155 cases, and each CUDA variant covers 186 complete-field cases and 48 serial-checksum comparisons. The [validation record](docs/VALIDATION.md) preserves the source hashes and test logs; [CPU](docs/CPU_EXPERIMENT.md) and [CUDA](docs/CUDA_EXPERIMENT.md) notes document the completed performance experiments.

Sources: the supplied course template for interfaces, ENCCS for the mathematical model and stability bound [1], and official parallel-programming documentation [2]-[5]. AI assistance is documented in AI_USAGE.md. The serial build, n=1024 output and all four test groups were also verified by the student.

## e) Expected parallelisation strategy (3-4 sentences each)

**OpenMP:** Use a persistent parallel region with static row distribution because each interior cell performs the same update. Threads read the current field and write distinct cells in the next field, preserving the serial expression order. A worksharing barrier completes all updates before a single thread swaps the shared pointers, followed by synchronization before the next step [2]. Evaluate 1, 2, 4, 8 and 16 threads, recording placement and investigating bandwidth saturation and synchronization overhead.

**MPI:** Distribute contiguous interior row blocks with a balanced quotient-and-remainder partition, including uneven row counts. Each process stores two halo rows and exchanges its current edge rows with neighbours using paired MPI_Sendrecv operations before computing dependent updates [3]. Gather the final interior cells into global row order for deterministic checksum validation, and measure the maximum elapsed interval across ranks. Evaluate 1, 2, 4, 8 and 16 processes; investigate nonblocking overlap only after the baseline exchange is correct.

**CUDA:** Map adjacent columns to adjacent threads using a two-dimensional launch and store both fields on the GPU throughout all time steps. Launch successive updates in the same stream and swap device pointers between steps, preserving fixed boundaries and handling partial blocks. Begin with global-memory access, then evaluate a shared-memory tile with a halo if measurements justify the extra synchronization [4]. Test at least four block configurations compatible with the supplied harness, report synchronized computation and transfer-inclusive times separately, and verify floating-point agreement with the serial expression [5].

## References

[1] ENCCS, "Solving heat equation with CUDA," OpenACC/CUDA for beginners. [Online]. Available: https://enccs.github.io/OpenACC-CUDA-beginners/2.02_cuda-heat-equation/. Accessed: Nov. 11, 2026.

[2] OpenMP Architecture Review Board, "OpenMP API Specification, Version 5.2," Nov. 2021. [Online]. Available: https://www.openmp.org/spec-html/5.2/openmp.html. Accessed: Nov. 11, 2026.

[3] MPI Forum, "MPI: A Message-Passing Interface Standard, Version 4.1," Nov. 2023. [Online]. Available: https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf. Accessed: Nov. 11, 2026.

[4] NVIDIA, "Using Shared Memory in CUDA C/C++." [Online]. Available: https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/. Accessed: Nov. 11, 2026.

[5] NVIDIA, "Floating Point and IEEE 754." [Online]. Available: https://docs.nvidia.com/cuda/floating-point/index.html. Accessed: Nov. 11, 2026.
