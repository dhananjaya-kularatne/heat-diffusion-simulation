# Heat Diffusion Simulation

A two-dimensional heat-diffusion model implemented in serial C, OpenMP, MPI, and CUDA. Each version uses the same numerical rule. The project includes correctness tests and benchmark tools for studying parallel performance on CPU and GPU hardware.

**Demo:** [Watch the project demonstration](https://youtu.be/wAa55_nhxnk)

## Model

The plate is a rectangular grid of temperature values. Its outer boundary remains at zero. Every interior cell is updated from its current value and its four direct neighbours:

```text
next = 0.5 * current + 0.125 * (above + below + left + right)
```

The simulation stores the grid in two arrays. During each time step it reads the completed current grid and writes the next values into the other grid. The arrays swap roles after the full step, so no cell reads a partly updated grid. The default simulation runs for 100 steps. The input `n` gives the exact number of interior cells; the program arranges them in a near-square grid where possible.

![A sample plate showing the fixed zero-temperature boundary and the four neighbours used to update one interior cell](docs/images/heat-grid-boundary.png)

*The interior values are illustrative. Every outer boundary cell remains at 0.0.*

## Implementations

| Version | How work is divided |
|---|---|
| Serial C | One CPU worker updates every interior cell; this is the reference result. |
| OpenMP | CPU threads share rows in one process, with a barrier between time steps. |
| MPI | Separate processes own row blocks and exchange neighbouring edge rows through halo cells. |
| CUDA | GPU threads update cells in parallel. The default kernel uses global memory; an optional tiled kernel uses shared memory. |

![Illustration of how Serial, OpenMP, MPI, and CUDA divide work on the same grid](docs/images/parallel-methods.png)

## Build and run

Commands below target Linux or WSL. The CPU implementations require a C compiler and GNU Make. MPI requires an MPI implementation. CUDA requires the NVIDIA CUDA Toolkit and a compatible NVIDIA GPU.

Build the CPU implementations:

```bash
make serial openmp mpi MPICC=mpicc.openmpi
```

Run serial and OpenMP with 1,024 interior cells:

```bash
./build/serial 1024
OMP_NUM_THREADS=4 ./build/openmp 1024
```

Run MPI with four processes using Open MPI:

```bash
mpirun.openmpi --oversubscribe -np 4 ./build/mpi 1024
```

Build and run CUDA on a Tesla T4 (compute capability 7.5):

```bash
make cuda CUDA_ARCH=sm_75
./build/cuda 4000000 256
```

The second CUDA argument selects threads per block. Supported values are multiples of 32 from 32 through 1024, subject to the GPU's limits. To build and test the optional tiled kernel:

```bash
make cuda-tiled CUDA_ARCH=sm_75
CUDA_KERNEL=tiled CUDA_ARCH=sm_75 python3 tests/test_cuda.py
```

## Correctness

Each implementation reports a checksum: the row-major sum of the final interior temperatures. For the same input, parallel versions should match the serial checksum. Tests also compare complete grids with an independent reference, check boundaries and input handling, and exercise MPI communication and CUDA block sizes.

Run CPU correctness checks:

```bash
python3 tests/test_serial.py
python3 tests/test_openmp.py
python3 tests/test_mpi.py
python3 tests/test_mpi_fields.py
python3 tests/test_mpi_launch.py
python3 tests/test_check.py
```

Run a cross-version check at a smaller workload:

```bash
make check N=200000 MPIEXEC=mpirun.openmpi MPIEXEC_FLAGS=--oversubscribe
```

CUDA tests require `nvcc` and an NVIDIA GPU:

```bash
python3 tests/test_cuda.py
```

## Benchmark results

The measurements below used 4,000,000 interior cells (2,000 x 2,000), 100 steps, one warm-up per configuration, and five measured repetitions. Values are medians. CPU and GPU runs used different machines, so compare each parallel result only with the serial baseline from the same environment.

| Environment | Version and setting | Median time | Speedup over same-machine serial |
|---|---|---:|---:|
| WSL 2 on Intel Core Ultra 5 125H | Serial | 0.714112 s | 1.00x |
| WSL 2 on Intel Core Ultra 5 125H | OpenMP, 8 threads | 0.257924 s | 2.77x |
| WSL 2 on Intel Core Ultra 5 125H | MPI, 4 processes | 0.311135 s | 2.30x |
| Google Colab Tesla T4 | Serial | 0.698382 s | 1.00x |
| Google Colab Tesla T4 | CUDA, 256 threads per block | 0.070592 s | 9.89x |

These are results from one WSL host and one Colab GPU session, not guarantees for other hardware. The CUDA timing includes transfers and whole-program work, not just kernel execution.

![Measured CPU and GPU performance comparisons, using a separate serial baseline for each environment](results/comparison.png)

### Figures and data

- [OpenMP scaling](results/openmp_scaling.png)
- [MPI scaling](results/mpi_scaling.png)
- [CUDA block-size comparison](results/cuda_blocksize.png)
- [CUDA memory experiment plot](results/cuda_experiment_20261118T173403Z.png)
- [Combined selected measurements](results/timings.csv)
- [Selected CPU measurements](results/cpu_experiment_20261119T174753Z.csv)
- [OpenMP wait-policy measurements](results/omp_wait_policy_20261119.csv)
- [CUDA measurements](results/cuda_experiment_20261118T173403Z.csv)
- [CPU scaling and wait-policy analysis](docs/CPU_EXPERIMENT.md)
- [CUDA block-size experiment analysis](docs/CUDA_EXPERIMENT.md)

Benchmark scripts in `bench/` collect repeated runs, validate checksums, and record configurations. CPU data was collected in Ubuntu under WSL; CUDA data was collected on a Tesla T4 in Colab. Plots show observed variation and are not confidence intervals.

## Project layout

```text
src/       Serial, OpenMP, MPI, and CUDA solvers plus shared model helpers
tests/     Numerical reference, input, MPI, CUDA, and benchmark tests
bench/     Benchmark collection and plotting tools
results/   Selected measurement data and generated figures
docs/      CPU and CUDA experiment methodology and analysis
Makefile   Build and cross-version correctness targets
```

## Development note

AI tools assisted with brainstorming, code-structure ideas, troubleshooting, experiment planning, and documentation. The implementations and benchmark results were checked with reference tests and recorded runs.
