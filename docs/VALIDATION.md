# Combined correctness verification - 20 November 2026

All four implementations were built and checked together on Google Colab with a Tesla T4. Both strict checks passed without skips. This session verifies correctness; its smoke/profiler timings do not replace the repeated performance experiments.

## Captured evidence

- [Command outputs and hardware record](../results/combined_verification_20261120.json)
- [Complete execution log](../results/combined_verification_20261120.log)
- [Source package SHA-256 manifest](../results/combined_verification_20261120.manifest.json)
- [Raw Nsight Compute summary](../results/ncu_summary_20261120.csv)

The manifest identifies source commit aac0405517d2237a40e0fbe9f77e38ab461473ff. Its source hashes were independently reconciled with the local repository after LF normalization. The returned records contain 24 successful commands and ten test-suite invocations, totaling 76 passing unittest methods. Field-case counts below include subcases inside those methods.

## Environment and commands

The runtime reported Tesla T4, compute capability 7.5, 40 SMs, warp size 32 and 15,637,086,208 bytes available through cudaDeviceProp.totalGlobalMem. nvidia-smi reported 15360 MiB device memory; these interfaces report different memory quantities. The software was nvcc 13.0.88, driver 580.82.07 and Open MPI 4.1.6. The captured lscpu output describes this validation VM, independently of the earlier benchmark environments.

```bash
make serial openmp mpi cuda cuda-tiled MPICC=mpicc.openmpi CUDA_ARCH=native
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE make check N=200000 REQUIRE_ALL=1 MPIEXEC=mpirun.openmpi MPIEXEC_FLAGS='--oversubscribe --bind-to none'
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE make check N=4000000 REQUIRE_ALL=1 MPIEXEC=mpirun.openmpi MPIEXEC_FLAGS='--oversubscribe --bind-to none'
```

Both checks used four OpenMP threads, four active MPI ranks and the global CUDA kernel with 256 threads/block. Serial references were 9589310.345386 at n=200000 and 196610760.913513 at n=4000000. The CUDA build used native targeting on the T4 for this validation, whereas the 18 November benchmark used explicit sm_75. Colab executes notebook commands as root; the child-process environment set OMPI_ALLOW_RUN_AS_ROOT=1 and OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 for this temporary VM. Normal-user local runs do not need these variables.

## Tests and sanitizer coverage

| Suite | Passing methods | Coverage |
|---|---:|---|
| Checker | 7 | Strict missing-build failure, exit/output validation and data preservation |
| MPI launcher/entrypoint | 12 | Runtime detection, flags and failure handling |
| Serial | 4 | Independent complete-field reference, boundaries, CLI and invalid input |
| OpenMP | 22 | Required thread counts, complete fields and actual-team reporting |
| MPI integration | 4 | Required process counts, idle ranks, checksum/timing and invalid input |
| MPI complete fields | 1 | 155 subcases, including uneven partitions and fixed boundaries |
| CPU collector | 7 | Fake-executable orchestration and sample rejection |
| CUDA collector | 7 | Fake-executable orchestration and sample rejection |
| CUDA global | 6 | 186 complete-field cases and 48 serial-checksum comparisons, plus CLI/timing/profile checks |
| CUDA tiled | 6 | The same GPU coverage for the shared-memory variant |

Compute Sanitizer memcheck and synccheck each reported zero errors for the tiled n=1023, block=256 case. This establishes coverage for that tested case, not every possible grid. All tests and both strict checks left results/timings.csv unchanged: SHA-256 b4abd1c530bc74f14ebd3891122e9ae5c89ca5783b4f6273e7bfd75197b2e5b8.

## Single-kernel profiling observation

Nsight Compute successfully sampled one global heat_step launch after skipping two matching launches, at n=4000000 and block=256 (32 x 8). The launch grid was 63 x 250. Only the SpeedOfLight section was requested; the profiler version and pipeline breakdown were not captured.

```bash
ncu --kernel-name-base function --kernel-name heat_step --launch-skip 2 --launch-count 1 --section SpeedOfLight --csv --log-file ncu_summary.csv /absolute/path/to/build/cuda 4000000 256
```

| Metric | Recorded value |
|---|---:|
| Compute (SM) Throughput | 83.19% |
| Memory Throughput | 42.01% |
| DRAM Throughput | 42.01% |
| L1/TEX Cache Throughput | 28.48% |
| L2 Cache Throughput | 14.91% |
| Kernel duration | 621600 ns |
| SM frequency | 584941441.44 Hz |
| DRAM frequency | 4995212355.21 Hz |

The sampled kernel shows stronger compute-resource utilization than memory utilization. This supports investigating compute-pipeline pressure on this T4 instead of declaring the solver memory-bound from low source arithmetic intensity alone. The aggregate metrics do not identify FP64 as the limiting pipeline. A pipeline-specific breakdown and repeated samples with recorded clock/cache controls are needed for that conclusion.

NVIDIA documents that throughput metrics summarize utilization relative to peak rates, and that profiler replay, clock control and cache control can affect observations. The single profiled duration and instrumented program time are therefore excluded from the benchmark dataset and are not compared directly with the earlier CUDA-event medians. [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/).

## Scope remaining

This was x86_64 validation, not an ARM64 marking-machine run. It does not establish multi-node MPI scaling. Screenshots of actual executions, the demonstration video, the student's personal AI reflection and the final submission/process audit remain separate requirements.
