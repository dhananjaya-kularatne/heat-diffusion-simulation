# CPU scaling and OpenMP wait policy - 19 November 2026

The selected CPU sweep uses passive OpenMP waiting. Its serial median was 0.714112 s; the best observed OpenMP median was 0.257924 s at 8 threads (2.769x speedup) and MPI was 0.311135 s at 4 processes (2.295x). Close configurations have overlapping observed ranges; these are observations for one laptop/WSL session.

## Sources and protocol

- [Initial default-policy sweep](../results/cpu_experiment_20261119T174057Z.csv) and its adjacent metadata: 55 measured samples, retained as collected.
- [Interleaved wait-policy comparison](../results/omp_wait_policy_20261119.csv) and its adjacent metadata: 30 measured samples at 4, 8 and 16 threads.
- [Selected passive-policy sweep](../results/cpu_experiment_20261119T174753Z.csv) and its adjacent metadata: 55 measured samples used in the final CPU figures.

All runs used n=4,000,000 interior cells (2000 x 2000), double precision and 100 steps. Each configuration received one excluded warm-up and five measured repetitions. Orders within repetitions were shuffled with seed 3082. Every accepted run matched checksum 196610760.913513 and reported the requested actual team or process count. The audit matched every raw sample to its execution log. Source hashes were verified at import; initial and selected sweeps used identical binary hashes.

## Environment and timing

The Windows host is Intel Core Ultra 5 125H with 14 physical cores and 18 logical processors. WSL 2 exposes 18 logical processors but reports a virtual nine-core/two-thread topology; this is not the physical host topology. WSL had approximately 7.4 GiB total memory. The software was Ubuntu 24.04 under WSL, GCC 13.3.0, Open MPI 4.1.6 and GNU OpenMP/libgomp. Build commands and Windows/WSL hardware observations are preserved in metadata. Builds used -O2 -Wall, with -fopenmp for OpenMP.

OpenMP used OMP_DYNAMIC=FALSE and OMP_PROC_BIND=FALSE. The selected sweep additionally used OMP_WAIT_POLICY=PASSIVE; GOMP_SPINCOUNT was unset. MPI used --oversubscribe --use-hwthread-cpus --bind-to none, allowing the 18 logical processors as slots without fixed process binding. All MPI runs were single-machine multiprocess experiments, not a distributed cluster. The requested maximum of 16 was below the exposed logical count, but did not represent 16 independent physical cores.

Reported wall time includes allocation, initialization, stencil work, checksum and cleanup. OpenMP team setup and synchronization are included. MPI reports the maximum elapsed compute interval across ranks, including local setup, halo communication, final gathering and root checksum. MPI initialization/finalization, the initial world barrier and the final timing reduction are excluded. Launcher wall-clock duration is not used as the MPI result.

## OpenMP waiting experiment

The initial sweep slowed sharply at 16 threads. The follow-up shuffled DEFAULT and PASSIVE runs within each repetition at the same thread counts, using the same executable and validated collector. GOMP_SPINCOUNT was unset for both policies. DEFAULT leaves OMP_WAIT_POLICY unset; it is not an explicit ACTIVE setting.

| Threads | Default median (s) | Passive median (s) | Default / passive |
|---|---:|---:|---:|
| 4 | 0.280547 | 0.282883 | 0.992 |
| 8 | 0.329907 | 0.249150 | 1.324 |
| 16 | 1.931672 | 0.262902 | 7.347 |

At 16 threads the interleaved median fell from 1.931672 s to 0.262902 s (7.347x). This demonstrates strong sensitivity to barrier-wait policy on this host. GCC documents that an unset wait policy uses a nonzero busy-wait spin count by default, while PASSIVE uses zero unless GOMP_SPINCOUNT overrides it. This supports investigating waiting/scheduling overhead; it does not isolate physical core placement, thermal throttling or every hardware cause. [GNU libgomp documentation](https://gcc.gnu.org/onlinedocs/gcc-13.3.0/libgomp.pdf)

After this comparison, the entire CPU sweep was repeated with PASSIVE explicitly set. The repeated sweep has its own measured serial baseline; times from the two separate sweeps are not mixed. No numerical solver code was changed for this tuning.

## Selected sweep

Speedup is the selected WSL serial median divided by the parallel median. Efficiency is speedup divided by threads/processes, expressed as a percentage. Ranges are observed min/max, not confidence intervals.

| Implementation | Count | Median (s) | Observed range (s) | Speedup (x) | Efficiency |
|---|---:|---:|---:|---:|---:|
| openmp | 1 | 0.702313 | 0.686280 - 0.819015 | 1.017 | 101.68% |
| openmp | 2 | 0.447304 | 0.393749 - 0.476969 | 1.596 | 79.82% |
| openmp | 4 | 0.295286 | 0.287406 - 0.316548 | 2.418 | 60.46% |
| openmp | 8 | 0.257924 | 0.239770 - 0.293298 | 2.769 | 34.61% |
| openmp | 16 | 0.260319 | 0.257063 - 0.285573 | 2.743 | 17.15% |
| mpi | 1 | 0.759803 | 0.752944 - 0.789265 | 0.940 | 93.99% |
| mpi | 2 | 0.430565 | 0.398524 - 0.489285 | 1.659 | 82.93% |
| mpi | 4 | 0.311135 | 0.300823 - 0.340074 | 2.295 | 57.38% |
| mpi | 8 | 0.311947 | 0.233948 - 0.692364 | 2.289 | 28.62% |
| mpi | 16 | 1.549814 | 1.154266 - 1.636996 | 0.461 | 2.88% |

OpenMP 8/16-thread medians and MPI 4/8-process medians are close relative to the observed variation; the lowest median does not establish a universal optimum. The single-thread OpenMP efficiency slightly above 100% is an estimated ratio from separate noisy runs with overlapping ranges. MPI at 16 processes remains slower than serial. More communication/synchronization relative to per-rank work, MPI progress, host scheduling and hybrid/virtual CPU topology are plausible contributors; no profiler data here isolates their shares. At this workload 2000 rows divide evenly among all tested process counts, so the decomposition has equal owned-row counts.

The measurements include uncontrolled host activity and CPU frequency/power behaviour. No fixed-frequency, power-plan or physical-core mapping claim is made. GPU timings remain associated with Colab and its own serial baseline. The four figures distinguish environments; cross-machine timing differences do not isolate the programming model alone.
