# 2-D Heat Diffusion Using a Jacobi Stencil

SE3082 Assignment 03 | Kularatne R.A.D | IT24103431 | Domain 1

## 1. Parallelisation strategies

The solver models heat spreading across a rectangular plate. A cell uses its current temperature and four immediate neighbours to calculate its next temperature. The benchmark has 4,000,000 interior cells (2000 x 2000), double precision and 100 time steps. Interior values start at global row-major index modulo 100; the surrounding physical boundary remains zero. The proposed workload was used after the lecturer replied "APPROVE"; the reply did not separately specify a numeric size.

```text
next = 0.5*centre + 0.125*((north + south + west) + east)
```

For equal grid spacing this is the explicit heat update with diffusivity*dt/dx^2 = 0.125, below the two-dimensional stability limit of 0.25 [1]. Two contiguous buffers prevent a time step from reading partially updated values. The work is O(Tn), storage O(n). All versions share the cell expression and deterministic host checksum order; CUDA uses --fmad=false to avoid fused-operation differences [5].

### 1.1 OpenMP: shared memory and static rows

One persistent CPU thread team executes all time steps. An omp for with schedule(static) distributes contiguous interior rows, giving equal-cost cells and local sequential column access. Each thread writes distinct cells, so no atomics are needed. The loop barrier completes every write before one thread swaps the shared pointers; the single-region barrier publishes the swap before the next step [2]. Contiguous row ownership limits cache-line sharing to partition edges, rather than interleaving neighbouring writes. Allocation, initialization and the final checksum remain serial. The tests record the actual team size to detect a smaller team than requested.

### 1.2 MPI: separate row partitions and halo exchange

Ranks own contiguous row blocks. Quotient-and-remainder partitioning gives earlier ranks one extra row when needed; an active communicator excludes ranks with no rows. Each rank stores two halo rows. Before every update, two MPI_Sendrecv calls exchange current edge rows with adjacent ranks; MPI_PROC_NULL preserves the outer zero boundary [3]. The 2000 benchmark rows divide evenly across all tested process counts. MPI_Gatherv collects final owned rows at rank zero for the same checksum order as serial. This deliberately retains gathering and serial checksum costs. The current exchange is blocking; it does not overlap communication with interior work.

### 1.3 CUDA: adjacent columns and device-resident buffers

A two-dimensional launch maps one interior cell to each GPU thread. Blocks have 32 columns and block_size/32 rows, so adjacent lanes access adjacent doubles. Bounds checks handle partial blocks. Both fields stay on the GPU for all 100 updates; launches in one stream order successive whole-grid steps. The final field is copied to the host for deterministic summation. An optional tiled version cooperatively loads a shared-memory tile and halo. Every thread, including those outside a partial edge, reaches __syncthreads before valid threads compute. This variant is retained as an experiment; measured program time favoured the simpler global-memory kernel [4].

## 2. Runtime configuration and validation

| Environment | CPU and memory | GPU and software |
|---|---|---|
| Laptop / WSL 2 | Core Ultra 5 125H; 14 physical / 18 logical host cores; 18 logical CPUs exposed to WSL. About 7.4 GiB WSL RAM. | Intel Arc (unused for CUDA). Windows 11; Ubuntu 24.04.3; GCC 13.3.0; Open MPI 4.1.6. |
| Colab benchmark | Intel Xeon @ 2.00 GHz; 2 logical CPUs exposed. Linux x86_64, kernel 6.6.159+, glibc 2.39. | Tesla T4; 15360 MiB reported GPU memory. GCC 13.3.0; nvcc 13.0.88; driver 580.82.07. |

The WSL topology reports nine virtual cores with two threads each; this is not the Windows host physical topology. The T4 vendor specification lists 2560 CUDA cores [7]; a runtime query during 20 November validation confirmed 40 SMs and compute capability 7.5. CPU and GPU results use separate machines and serial baselines. Cross-machine time differences cannot isolate the programming model.

### Build and execution settings

CPU executables use -O2 -Wall, with -fopenmp for OpenMP and the Open MPI compiler wrapper for MPI. The measured CUDA builds use -O2 --fmad=false -arch=sm_75; the tiled build adds -DHEAT_CUDA_TILED=1. OpenMP sweeps 1, 2, 4, 8 and 16 threads with OMP_DYNAMIC=FALSE and OMP_PROC_BIND=FALSE. The selected sweep sets OMP_WAIT_POLICY=PASSIVE, with GOMP_SPINCOUNT unset. MPI sweeps the same process counts using --oversubscribe --use-hwthread-cpus --bind-to none. MPI measurements are single-host tests. CUDA sweeps 32, 64, 128, 256, 512 and 1024 threads per block for both variants.

### Measurement protocol and timing boundaries

Each configuration receives one excluded warm-up and five measured repetitions. Configuration order is shuffled within each repetition using seed 3082. Every accepted performance run matches checksum 196610760.913513 and the requested configuration. Reported times are medians; figure whiskers are observed minimum/maximum ranges, not confidence intervals. The selected CPU sweep contains 55 samples; the GPU experiment contains 65. The final 90-row timings.csv selects all CPU configurations and the global CUDA variant, retaining five serial rows per environment.

Serial and OpenMP wall intervals include allocation, initialization, updates, checksum and cleanup; OpenMP includes team setup and barriers. MPI reports the maximum rank interval, including partition setup, halo exchange, gathering, checksum and cleanup. MPI_Init/Finalize, the initial world barrier and final time reduction are excluded. CUDA program wall time includes host/device allocation, initialization, transfers, updates, synchronization, checksum and cleanup, but excludes first-use context startup. GPU profiling was enabled during measurement, adding event setup/record/destroy overhead. The event interval spans the 100 launches, including launch gaps, and excludes transfers.

### Correctness and evidence preservation

On 20 November, all four implementations passed strict combined Colab checks at n=200000 and n=4000000 without skips. Ten suite invocations passed 76 test methods; subcases include 155 MPI complete-field cases and, per CUDA variant, 186 field cases and 48 exact serial-checksum comparisons. Tests also cover fixed/nonzero boundaries, zero/odd/even steps, uneven partitions, partial GPU blocks and invalid input. Tiled memcheck and synccheck reported zero errors for n=1023, block=256. Source hashes were reconciled and the measured timing CSV remained unchanged. docs/VALIDATION.md links the captured evidence.

Raw CSV files, metadata, source/binary hashes and per-run logs are retained in results/. bench/assemble_results.py creates the final dataset; bench/plot_results.py produces the four figures. The checker runs executables in temporary directories so validation does not append smoke-test timings to the measured dataset. CPU and CUDA experiment notes document complete configuration tables and excluded warm-ups.

## 3. Performance analysis

Speedup S = median(serial in the same environment) / median(parallel). CPU efficiency E = 100*S/p, where p is threads or processes. CUDA block size is not a processor count, so that efficiency formula is not applied to GPU blocks. Table 1 identifies the lowest observed program-time median, rather than a proven universal optimum.

Table 1. Best observed medians; separate serial references.

| Implementation / environment | Best configuration | Median (s) | Speedup | Efficiency |
|---|---|---|---|---|
| Serial / WSL | 1 | 0.714112 | 1.000x | - |
| Serial / Colab | 1 | 0.698382 | 1.000x | - |
| OpenMP / WSL | 8 threads | 0.257924 | 2.769x | 34.61% |
| MPI / WSL | 4 processes | 0.311135 | 2.295x | 57.38% |
| CUDA / Colab | 256 threads/block | 0.070592 | 9.893x | - |

### CPU scaling, synchronization and communication

OpenMP improves to 0.257924 s at eight threads, but sixteen gives 0.260319 s. MPI improves to 0.311135 s at four processes; eight is close at 0.311947 s with wider variation, while sixteen slows to 1.549814 s. OpenMP 8/16 and MPI 4/8 observed ranges overlap (Figures 1-2). Equal row counts rule out uneven partition sizes for this benchmark. Shared memory traffic, repeated synchronization, MPI progress and host scheduling are plausible contributors; timings alone do not separate their costs. Initialization, gathering and checksum also limit the parallel fraction.

An interleaved same-binary wait-policy experiment gives direct evidence of runtime overhead: at sixteen threads, the default-policy median was 1.931672 s versus 0.262902 s with PASSIVE, a 7.347x ratio. GNU libgomp documents nonzero default spinning when the policy is unset and zero for PASSIVE unless GOMP_SPINCOUNT overrides it [6]. The full CPU sweep was then repeated with PASSIVE and its own serial baseline; incompatible sweeps were not mixed. Single-thread OpenMP efficiency slightly above 100% reflects separate noisy measurements with overlapping ranges. It does not imply extra processing capacity.

### GPU configuration, tiling and whole-program overhead

The global kernel has its lowest program median at 256 threads/block: 0.070592 s, or 9.893x its Colab serial reference. Blocks 128/256/512 have close, overlapping ranges (Figure 3). The best tiled median, 0.074336 s at 64 threads, is 5.30% slower than the best global result; tiling fails to improve any tested block size. Cooperative loading, indexing and block barriers are possible costs, but cache/occupancy measurements were not collected in that timing experiment. At the selected global block size the device interval is 0.029574495 s. The 0.041017505 s wall-minus-device gap includes host work, transfers and other overhead; it is not a measurement of PCIe transfers alone.

### Compute versus memory limits

Six floating-point operations, five double loads and one store give a naive source estimate of 0.125 FLOP/byte, or 0.375 with ideal spatial reuse. These are not measured DRAM traffic. A separate 20 November Nsight Compute sample of one global-kernel launch reported compute (SM) throughput 83.19% versus memory/DRAM throughput 42.01% (621600 ns). This indicates stronger compute-resource pressure in that T4 sample, despite low arithmetic intensity. It does not identify FP64 as the limiting pipeline. Profiler clock/cache controls and replay affect observations [9]; this single profiled duration is excluded from benchmark times. Pipeline-specific counters and repeat profiling are needed before generalising to the full run or CPU bottlenecks.

## 4. Comparative analysis

For a large, regular plate with many time steps and sufficient device memory, the preferred starting point is the global CUDA implementation: independent cells provide abundant parallel work, adjacent columns support contiguous access, and the fields remain resident across steps. The measured 9.893x same-environment speedup supports this choice for the T4 workload, while Figure 4 keeps the two machines separate. More GPU resources do not guarantee proportional gains: double-precision capability, memory bandwidth, launch overhead and host transfers still matter. OpenMP offers the simplest shared-host path for moderate grids. MPI becomes useful when a grid needs several hosts or more aggregate memory, but these single-host results provide no evidence of multi-node speedup.

## 5. Critical reflection and further work

Two attempted improvements illustrate why performance claims need controls. Shared-memory tiling was correct but slower, so the global kernel was retained. The default OpenMP runtime waiting behaviour produced a severe high-thread slowdown; an interleaved policy comparison exposed that sensitivity before a complete repeat sweep. Launcher failures were also separated from solver errors: DEVLOG.md records the MPICH/Open MPI option mismatch and later OpenRTE/PRRTE slot detection. The final checker validates process status and exact output shape instead of accepting an empty or misleading checksum.

The main limits are one workload size, five repetitions, uncontrolled host activity, a virtual/hybrid CPU topology and different CPU/GPU machines. No ARM64 execution or multi-node MPI experiment is claimed. Next steps are pipeline-specific counters with matched profiler clock/cache settings, controlled thread/rank placement, and separate MPI exchange/gather timings. Nonblocking MPI could overlap interior work with halo exchange; a device-resident downstream consumer could avoid the final host transfer/checksum. Gains must be measured against the whole-program baseline. If all non-device work vanished, the selected global wall/event ratio gives an optimistic 2.387x ceiling, assuming its measured device interval stayed unchanged; this is not a forecast or transfer-only saving. The engineering lesson is to establish correctness, timing boundaries and runtime settings before attributing shorter times to a strategy. AI assistance is declared in AI_USAGE.md [8].

## 6. References

[1] ENCCS, "Solving heat equation with CUDA," OpenACC/CUDA for beginners. [Online]. Available: https://enccs.github.io/OpenACC-CUDA-beginners/2.02_cuda-heat-equation/. Accessed: Nov. 20, 2026.

[2] OpenMP Architecture Review Board, OpenMP API Specification, ver. 5.2, Nov. 2021. [Online]. Available: https://www.openmp.org/spec-html/5.2/openmp.html. Accessed: Nov. 20, 2026.

[3] MPI Forum, MPI: A Message-Passing Interface Standard, ver. 4.1, Nov. 2023. [Online]. Available: https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report.pdf. Accessed: Nov. 20, 2026.

[4] NVIDIA, CUDA C++ Best Practices Guide, release 13.0, 2025. [Online]. Available: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-best-practices-guide/index.html. Accessed: Nov. 20, 2026.

[5] NVIDIA, Floating Point and IEEE 754, release 13.0, 2025. [Online]. Available: https://docs.nvidia.com/cuda/archive/13.0.0/floating-point/index.html. Accessed: Nov. 20, 2026.

[6] Free Software Foundation, GNU Offloading and Multi Processing Runtime Library, GCC 13.3, sec. 4.21, "GOMP_SPINCOUNT." [Online]. Available: https://gcc.gnu.org/onlinedocs/gcc-13.3.0/libgomp.pdf. Accessed: Nov. 20, 2026.

[7] NVIDIA, "NVIDIA T4 Tensor Core GPU." [Online]. Available: https://www.nvidia.com/en-us/data-center/tesla-t4/. Accessed: Nov. 20, 2026.

[8] OpenAI, ChatGPT/Codex, project assistance, Nov. 11-20, 2026. Request summaries, assistance and reflection: AI_USAGE.md in the issued repository.

[9] NVIDIA, "Nsight Compute Profiling Guide." [Online]. Available: https://docs.nvidia.com/nsight-compute/ProfilingGuide/. Accessed: Nov. 20, 2026.

## Figures

The PDF has four single-spaced text pages. The following four landscape figure pages are excluded from that text-page count.

![Figure 1. OpenMP scaling on WSL. Passive waiting; one excluded warm-up and five measured repetitions per count. Speedup uses the WSL serial median.](../results/openmp_scaling.png)

Figure 1. OpenMP scaling on WSL. Passive waiting; one excluded warm-up and five measured repetitions per count. Speedup uses the WSL serial median.

![Figure 2. Single-host MPI scaling on WSL. Five measured repetitions per process count. Speedup uses the WSL serial median; processes were unbound.](../results/mpi_scaling.png)

Figure 2. Single-host MPI scaling on WSL. Five measured repetitions per process count. Speedup uses the WSL serial median; processes were unbound.

![Figure 3. Global-memory CUDA block-size sweep on Colab Tesla T4. Labels give total threads per block. Speedup uses the Colab serial median, with transfers included in program time.](../results/cuda_blocksize.png)

Figure 3. Global-memory CUDA block-size sweep on Colab Tesla T4. Labels give total threads per block. Speedup uses the Colab serial median, with transfers included in program time.

![Figure 4. Best observed configuration per model. WSL and Colab retain separate serial references; cross-machine bars do not isolate the programming model. All whiskers show observed min/max, not confidence intervals.](../results/comparison.png)

Figure 4. Best observed configuration per model. WSL and Colab retain separate serial references; cross-machine bars do not isolate the programming model. All whiskers show observed min/max, not confidence intervals.
