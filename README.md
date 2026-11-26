# SE3082 Assignment 03 - 2-D Heat Diffusion

| Field | Value |
|---|---|
| Student ID | IT24103431 |
| Name | Kularatne R.A.D |
| Project category | 1 - Physics Simulation and Computational Modelling |
| Project name | 2-D Heat Diffusion Using a Jacobi Stencil |

## Project status

The algorithm is approved, as confirmed by the student on 14 November 2026. The serial, OpenMP, MPI and CUDA solvers are implemented and tested. CPU checks used Ubuntu under WSL; CUDA checks used a Tesla T4 in Google Colab. The approval reply did not explicitly specify a benchmark size. CPU/GPU measurements and all four required figures are available. The strict combined four-version check passed on Colab on 20 November; the [validation record](docs/VALIDATION.md) includes source hashes, test logs and a GPU profiler sample. The [report](docs/REPORT.md) and [paginated PDF](docs/REPORT.pdf) are complete: four single-spaced text pages plus four graph pages, with measured performance, timing scopes, IEEE references and the separate profiler observation. [OpenMP/MPI/CUDA execution screenshots](docs/EXECUTION_EVIDENCE.md) cover all required CPU counts and six CUDA block configurations. The student-reviewed AI reflection is complete. The demonstration video/link and final submission/process checks remain outstanding.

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
python3 tests/test_mpi.py
python3 tests/test_mpi_fields.py
python3 tests/test_mpi_launch.py
python3 tests/test_check.py
```

The serial test suite checks complete fields against a separate Python reference, a hand-calculated cell, fixed boundaries, zero/odd/even iteration counts, square and non-square inputs, initialization, checksum output and invalid-input rejection. All four test groups passed. Test binaries run in temporary directories and do not append to the benchmark CSV.

The supplied cross-implementation check is:

```bash
make check
```

The checker requires a successful serial reference and one correctly tagged numeric checksum line from each executable it runs. Nonzero exits and extra stdout lines fail even when a checksum matches. Executables run in a temporary working directory, so smoke timings cannot append to the captured results CSV. On a GPU-capable machine, require every implementation with:

```bash
make check N=4000000 REQUIRE_ALL=1 MPIEXEC=mpirun.openmpi MPIEXEC_FLAGS=--oversubscribe
```

REQUIRE_ALL=1 turns missing executables into failures. The default permits missing optional toolchains, including CUDA on CPU-only CI. Seven checker regression groups cover output/exit handling, missing CUDA and dataset preservation.

On 20 November, all four executables passed together on Colab with REQUIRE_ALL=1 at n=200000 (checksum 9589310.345386) and n=4000000 (checksum 196610760.913513), without skips. Ten suite invocations passed 76 unittest methods, including both CUDA variants; tiled memcheck and synccheck reported zero errors for the tested n=1023, block=256 case. The source manifest matched and the measured timing CSV stayed unchanged. See [combined validation and profiling evidence](docs/VALIDATION.md).

## OpenMP implementation

```bash
make openmp
OMP_NUM_THREADS=4 ./build/openmp 1024
```

Expected output: openmp checksum 30791.036858.

One persistent team updates statically assigned row ranges. The worksharing-loop barrier completes all writes before a single thread swaps the buffers; the single-region barrier makes the new pointers visible before the next step. Initialization and the row-major checksum remain serial. The reported configuration records the actual team size, including when runtime limits reduce the requested count.

All 22 OpenMP tests passed. Coverage includes full-field reference checks at 1, 2, 4, 8 and 16 threads; odd/even step counts; non-square and prime inputs; invalid inputs; exact serial-checksum agreement through n=1000000; and actual-team reporting under a thread limit. These checks are correctness verification, not a performance evaluation.

## MPI implementation

```bash
make mpi
mpirun -np 4 ./build/mpi 1024
python3 tests/test_mpi.py
```

Expected output: mpi checksum 30791.036858.

Interior rows are distributed in balanced contiguous blocks; earlier ranks receive one extra row when necessary. Each active process owns two local buffers and two halo rows. Two MPI_Sendrecv calls exchange neighbouring interior edge rows before each update. When there are more processes than interior rows, MPI_Comm_split excludes idle ranks from the stencil communicator while retaining them in the final world timing reduction.

MPI_Gatherv collects the final owned rows on rank zero. A row-major checksum then uses the same accumulation order as serial. The reported time is the maximum elapsed compute interval across all world ranks; it includes local allocation and initialization, communicator setup, halo exchanges, final gathering, checksum calculation and cleanup. MPI startup, finalization and the timing reduction itself are outside that interval.

All four MPI integration test groups passed: exact serial-checksum agreement at 1, 2, 4, 8 and 16 processes for six sizes through n=1000000; idle-rank cases; one finite timing record from rank zero; and invalid-input rejection without a hang. Test executables run in temporary directories and do not add benchmark samples. Full-field validation also passed 155 cases across all five process counts, covering nonzero fixed boundaries, zero/odd/even iterations and a hand-calculated cell. Performance evaluation is complete; the measured process-count sweep and analysis are documented in [the CPU experiment](docs/CPU_EXPERIMENT.md). The baseline uses legacy MPI integer counts and requires the padded global grid to fit INT_MAX elements. Final gathering and root checksum accumulation introduce an O(n) serial cost and root memory requirement.

## MPI runtime selection

CI pins Ubuntu 24.04, installs Open MPI and explicitly matches its compiler and launcher. This avoids the Ubuntu 24.04 MPICH package configuration issue documented in [MPICH issue 7064](https://github.com/pmodels/mpich/issues/7064) and keeps the runner OS stable during [GitHub's migration of ubuntu-latest to Ubuntu 26.04](https://github.blog/changelog/2026-09-17-ubuntu-26-generally-available-and-latest-migration/).

```bash
make mpi MPICC=mpicc.openmpi
make check N=200000 MPIEXEC=mpirun.openmpi MPIEXEC_FLAGS=--oversubscribe
```

MPIEXEC selects the launcher in both make check and the benchmark script. Automatic flags recognize Open MPI, OpenRTE and PRRTE banners on either stdout or stderr. MPIEXEC_FLAGS can override automatic flags; CI explicitly supplies --oversubscribe because four MPI ranks can exceed the runner's available slots. MPICC and MPIEXEC must refer to compatible installations. The checker prints the launcher and flags, displays launch errors, rejects nonzero exits and rejects multiple result lines. Benchmark runs stop on MPI failure. Shell scripts and the Makefile retain LF endings through .gitattributes.

Twelve local orchestration regression groups passed using simulated Open MPI/OpenRTE/PRRTE and MPICH frontends, including the guards for captured datasets. Actual runtime verification used Open MPI 4.1.6. A deliberately one-slot host allocation reproduced the insufficient-slot failure without oversubscription, then passed the real n=200000 checker with both automatic and explicit flags. All 155 MPI full-field cases also passed through mpirun.openmpi. An earlier temporary smoke sweep produced the expected 11 CPU timing records without changing repository benchmark data. These are build/run checks, not the final performance evaluation. The student confirmed the corrected GitHub check passed after commit 2f669fd; actual PRRTE execution was not available locally.

## CUDA implementation

The GPU baseline was compiled and tested on a Google Colab Tesla T4 with CUDA toolkit 13.0 (nvcc 13.0.88) and driver 580.82.07. The following commands target that GPU; CUDA_ARCH can be changed for another device.

```bash
make serial cuda CUDA_ARCH=sm_75
./build/cuda 1024 256
CUDA_ARCH=sm_75 python3 tests/test_cuda.py
```

Expected output: cuda checksum 30791.036858.

One GPU thread updates one interior cell. A block has 32 columns and block-size/32 rows, so adjacent lanes access adjacent columns. Supported CLI block sizes are multiples of 32 from 32 through 1024, subject to device limits; the default is 256 (32 x 8). Threads outside a partial edge block return without writing. The baseline reads global memory and uses no shared-memory tile.

Two device buffers retain the fixed physical boundaries. Each kernel reads the current field and writes the next field. Host pointers swap after each launch, and the default stream orders the kernels so a step finishes before the next step executes. The shared heat_cell helper preserves the CPU expression, and the CUDA build disables multiply-add contraction with --fmad=false. The final field is copied back for the same deterministic host row-major checksum.

Reported wall time includes host allocation and initialization, device allocation, transfers in both directions, boundary initialization, all 100 updates, synchronization, checksum accumulation and cleanup. Initial device/context startup is excluded. No kernel-only timing or speedup is claimed from the correctness runs.

Both CUDA variants passed all six test groups on Colab. Per variant, full-field checks covered 186 cases across six block sizes (32, 64, 128, 256, 512 and 1024), six shapes, zero/odd/even steps, partial blocks, nonzero fixed boundaries and a hand-calculated cell. Another 48 runs per variant matched serial checksums exactly for eight input sizes through n=1000000. Tests also check default arguments, 18 invalid inputs, one finite timing record and optional profiling without changing the answer. All four serial reference test groups previously passed on Colab. The tests use temporary directories and require nvcc plus an NVIDIA GPU.

The optional shared-memory version builds separately, retaining global memory as the default:

```bash
make cuda-tiled CUDA_ARCH=sm_75
CUDA_KERNEL=tiled CUDA_ARCH=sm_75 python3 tests/test_cuda.py
```

Each block cooperatively loads a tile and its one-cell halo into dynamic shared memory, then every thread reaches a block barrier before valid interior threads update their cells. Threads outside a partial edge participate in loading and synchronization. The tile uses (block-width+2) x (block-height+2) doubles. On Colab, Compute Sanitizer memcheck and synccheck both reported zero errors for the tiled n=1023, block=256 case. Experimental direct runs use the distinct cuda_tiled timing-row tag.

Setting HEAT_CUDA_PROFILE=1 adds a stderr device-event interval around the 100 kernel launches, including launch gaps. Transfers are outside that interval. Event setup, recording and destruction add overhead to the profiled program wall time. Profiling is off by default; checksum stdout and the normal CUDA timing schema remain unchanged.

### CUDA experiment runner

```bash
python3 bench/benchmark_cuda.py --n 4000000 --reps 5
python3 tests/test_cuda_benchmark.py
```

The experiment runner measures a same-machine serial baseline and six CUDA block sizes. It checks every run against the serial checksum, excludes one warm-up per configuration, shuffles measured configurations with a recorded seed, and retains five repetitions by default. An optional --tiled-binary build/cuda_tiled adds the shared-memory implementation; the runner checks the executable's reported kernel identity. Optional CUDA event measurements are retained separately from transfer-inclusive program wall time; --require-profile rejects missing event measurements.

Raw trials go to results/cuda_experiment.csv with hardware, compiler, source/binary hashes and execution logs in the adjacent metadata JSON. Existing output paths are rejected. Program-written timing rows stay in a temporary directory, so this experiment does not overwrite the course results/timings.csv. The seven collector regression tests use fake executables and verify orchestration and failure handling, not GPU correctness or performance.

The [18 November CUDA experiment](docs/CUDA_EXPERIMENT.md) retains 65 measured samples and their metadata. At n=4000000, the best observed global-memory wall median was 70.592 ms (256 threads/block), versus 74.336 ms for shared memory (64 threads/block). The best tiled median was 5.30% slower, so the default remains global memory. These are five-run observations on one Colab machine; close configurations have overlapping observed ranges. The note distinguishes device timing from program wall time and includes the same-machine serial comparison.

Regenerate the experiment figure with matplotlib installed:

```bash
python3 bench/plot_cuda_experiment.py results/cuda_experiment_20261118T173403Z.csv
```

## CPU experiment runner

```bash
make serial openmp mpi MPICC=mpicc.openmpi
OMP_WAIT_POLICY=PASSIVE MPIEXEC=mpirun.openmpi python3 bench/benchmark_cpu.py --n 4000000 --reps 5
python3 tests/test_cpu_benchmark.py
```

The CPU collector measures serial and OpenMP/MPI configurations 1, 2, 4, 8 and 16 in the same environment. It excludes one warm-up per configuration and shuffles five measured repetitions by default. Every result must reproduce the serial checksum and report the requested actual thread/process count. Program failures, duplicate checksum output and nonpositive timings are rejected. Default settings yield 55 measured samples and 11 excluded warm-ups.

OpenMP dynamic teams and forced affinity are disabled. Automatic Open MPI options use hardware threads as slots, disable binding and permit oversubscription; explicit MPIEXEC_FLAGS override these defaults. The metadata records the effective launcher, OpenMP settings, WSL affinity/topology, compiler versions, source/binary hashes and execution logs. A --host-metadata JSON can retain the Windows host hardware view alongside WSL's virtual topology.

Results default to results/cpu_experiment.csv with an adjacent metadata JSON; --output chooses a dated path. Existing output files and results/timings.csv are preserved. CPU results must use their own serial baseline and remain distinct from the Colab GPU experiment. Seven regression test groups exercise the collector with fake executables; they do not measure real CPU performance.

The [19 November CPU experiment](docs/CPU_EXPERIMENT.md) retains both complete sweeps and the interleaved default/passive waiting study. At 16 threads, passive waiting reduced the study median from 1.931672 s to 0.262902 s. The selected complete sweep uses PASSIVE explicitly and has its own serial median of 0.714112 s. Its best observed OpenMP median is 0.257924 s at 8 threads (2.769x); MPI is 0.311135 s at 4 processes (2.295x). Close configurations have overlapping observed ranges. The study changes runtime settings, not the numerical solver.

Reproduce the policy comparison with a new output path:

```bash
python3 bench/benchmark_omp_wait.py --output results/omp_wait_policy_new.csv
```

## Performance evaluation

```bash
CPU_CSV=results/cpu_experiment_20261119T174753Z.csv CUDA_CSV=results/cuda_experiment_20261118T173403Z.csv bash bench/run_benchmarks.sh
python3 bench/plot_results.py
```

Run these commands in Ubuntu/WSL. The benchmark entrypoint assembles the selected captured sources when CPU_CSV and CUDA_CSV are supplied. Without them, its original single-machine sweep remains available until assembled metadata exists; it then protects the captured course dataset rather than overwriting it. For new measurements, use the collectors with fresh output paths and explicitly reassemble the chosen sources.

results/timings.csv contains 90 measured rows: 55 from the selected WSL CPU sweep and 35 from the Colab serial/global-memory CUDA sweep. The original impl, config, n and seconds columns are retained, followed by environment, repeat and checksum. Each environment keeps five serial measurements. The adjacent metadata records source hashes, selection and timing scopes, and the plotter checks the assembled CSV hash. Raw sweeps and the discarded optimization alternatives remain preserved in their own files.

The figures are results/openmp_scaling.png, results/mpi_scaling.png, results/cuda_blocksize.png and results/comparison.png. Each contains time and speedup panels, using the corresponding environment's serial median. Observed min/max whiskers describe variation; they are not confidence intervals. The comparison separates WSL and Colab groups, since different hardware and GPU profiling overhead prevent treating cross-group time differences as a controlled comparison of programming models. CUDA speedup is not divided by threads per block to claim CPU-style efficiency.

Evaluation uses the approved proposal workload: n=4000000 interior cells (2000 x 2000), with 100 time steps. The lecturer replied "APPROVE" without separately specifying a numeric size. Explicit N values avoid the different defaults in the supplied Makefile and benchmark script.

The serial timing interval includes shape selection, allocation, initialization, stencil updates, checksum accumulation and deallocation. The CPU and CUDA experiment notes document the measured settings, speedup/efficiency, timing scopes and limitations. All required configuration sweeps and four figures are present. The combined four-implementation correctness run and report are complete. The report distinguishes the WSL/Colab baselines, whole-program versus device intervals, and measured profiler evidence versus bottleneck hypotheses. OpenMP/MPI/CUDA execution screenshots are indexed in [execution evidence](docs/EXECUTION_EVIDENCE.md). The student-reviewed AI reflection is complete. The demonstration video/link and final access/submission/viva checks remain outstanding.

## Submission files

Student information is recorded in STUDENT.md, the algorithm proposal in PROPOSAL.md, development sessions in DEVLOG.md, and AI assistance in AI_USAGE.md. Source code is under src/. Final benchmark data and graphs belong in results/, and the report belongs in docs/.

## Execution capture

```bash
OMP_WAIT_POLICY=PASSIVE MPIEXEC=mpirun.openmpi python3 bench/capture_runs.py --impl cpu --output results/execution_new_cpu
python3 bench/capture_runs.py --impl cuda --output results/execution_new_cuda
python3 tests/test_capture_runs.py
```

Run in Ubuntu/WSL, or a GPU-capable Linux environment for CUDA. The capture runner prints the actual commands, solver outputs and validated checksums for OpenMP/MPI counts 1, 2, 4, 8 and 16, and six CUDA block sizes. It checks one serial reference in the same environment, rejects a failed solver or incorrect actual configuration, and saves execution.log plus execution.json in a new directory. Existing evidence directories are never overwritten. A failed capture remains marked incomplete.

These single executions support screenshots and demonstrations; they are not replacement benchmark medians. Solvers execute in temporary directories, and the runner verifies that the course timing dataset stays unchanged. CUDA capture enables the existing device-event profiler and retains that interval separately. No screenshot is generated from text logs: actual on-screen captures remain distinct evidence. Four integrity tests use fake executables; real local CPU execution is indexed in [execution evidence](docs/EXECUTION_EVIDENCE.md).
