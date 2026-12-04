# CUDA memory experiment - 18 November 2026

The global-memory baseline remains the default. In this Colab run its best observed median program wall time was 70.592 ms at 256 threads per block, compared with 74.336 ms for the best shared-memory configuration (64 threads). The latter was 5.30% slower. This is a measured outcome for this workload and environment, not a general claim about shared memory.

## Data and protocol

- [Raw samples](../results/cuda_experiment_20261118T173403Z.csv): 65 measured rows; retained unchanged from the Colab archive.
- [Metadata](../results/cuda_experiment_20261118T173403Z.metadata.json): hardware, compiler versions, build environment, source/binary hashes and all 78 run logs, including 13 excluded warm-ups.
- [Timing figure](../results/cuda_experiment_20261118T173403Z.png): medians and observed minimum/maximum ranges.

The workload was n=4,000,000 interior cells (2000 x 2000), double precision and 100 time steps. Each configuration received one warm-up and five measured repetitions. A recorded random seed of 3082 shuffled the order within each measured repetition. Every run matched the same serial checksum, 196610760.913513. The same-machine serial median was 0.698382 s.

The environment was Google Colab: Tesla T4, 15360 MiB GPU memory, driver 580.82.07 and nvcc 13.0.88; the host exposed two logical CPUs and identified itself as Intel Xeon CPU @ 2.00GHz. GCC was 13.3.0. Serial used -O2 -Wall. Both GPU builds used -O2 --fmad=false -arch=sm_75; the tiled build additionally used -DHEAT_CUDA_TILED=1. Local WSL CPU measurements are not mixed into this comparison.

## Measurements

All table times are medians in milliseconds. The block label gives total threads followed by columns x rows.

| Block | Global wall | Tiled wall | Global device | Tiled device |
|---|---:|---:|---:|---:|
| 32 (32 x 1) | 75.454 | 95.632 | 30.226 | 54.745 |
| 64 (32 x 2) | 71.855 | 74.336 | 29.222 | 34.191 |
| 128 (32 x 4) | 70.937 | 74.368 | 29.283 | 31.783 |
| 256 (32 x 8) | 70.592 | 74.424 | 29.574 | 32.964 |
| 512 (32 x 16) | 71.000 | 78.191 | 30.317 | 36.868 |
| 1024 (32 x 32) | 75.866 | 94.203 | 34.823 | 52.101 |

The best global wall-time configuration was 9.89x faster than the same-machine serial baseline; the best tiled configuration was 9.39x faster. These speedups use program wall time on both sides, not the device interval as the GPU denominator.

Program wall time includes host/device allocation, initialization, transfers, updates, synchronization, checksum and cleanup. First-use CUDA context startup is excluded. Profiling was enabled for GPU measurements, so event creation, recording and destruction also contribute to wall time. The device interval spans the 100 ordered kernel launches, including launch gaps, and excludes transfers. The difference between the two timings cannot be attributed solely to transfer cost.

## Correctness and interpretation

Both variants passed all six GPU test groups, including 186 complete-field cases and 48 exact serial-checksum comparisons per variant, plus input, timing and profiling checks. Compute Sanitizer memcheck and synccheck each reported zero errors for the tiled n=1023, block=256 case. These sanitizer results cover that tested case. The measurement source hashes were verified at import and identify the experiment sources in commit d1f3c66, before subsequent CI edits.

Tiling did not improve the median at any of the six tested block sizes. Extra cooperative loading, indexing and block synchronization are plausible costs, but this experiment did not profile cache hits, occupancy or memory bandwidth and does not isolate the cause. Global blocks of 128, 256 and 512 threads produced close wall-time medians with overlapping observed ranges; 256 is the best observed median, not a proven universal optimum. The fastest global device-event median used 64 threads, showing that the best device interval need not produce the best whole-program time.

This is one Colab session at one workload size with five repetitions. The figure's whiskers show observed min/max, not confidence intervals. The global kernel and 256-thread default are retained; the tiled variant remains available for reproducible comparison. The subsequent [CPU experiment](CPU_EXPERIMENT.md) and four comparison figures retain a separate WSL serial baseline; the Colab data continue to use their own serial baseline.
