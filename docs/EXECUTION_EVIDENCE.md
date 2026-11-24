# Execution evidence

The local CPU capture contains eleven actual executions at n=4000000 and 100 time steps: one serial reference, five OpenMP configurations and five MPI configurations. Every run matched checksum 196610760.913513 and reported the requested actual team/process count. These single runs support execution evidence, not a new performance study.

- [CPU execution log](../results/execution_20261121_wsl/execution.log)
- [CPU outputs, settings, source/binary hashes and hardware metadata](../results/execution_20261121_wsl/execution.json)

OpenMP used PASSIVE waiting with dynamic teams and forced binding disabled. MPI used Open MPI with --oversubscribe --use-hwthread-cpus --bind-to none. Counts were 1, 2, 4, 8 and 16 for both models. Sources were rebuilt with the existing Makefile before capture. The collected source hashes were reconciled after the run.

The 90-row benchmark dataset remained unchanged (SHA-256 b4abd1c530bc74f14ebd3891122e9ae5c89ca5783b4f6273e7bfd75197b2e5b8). No demonstration-run timings enter the report's median performance tables or figures. The earlier [combined validation](VALIDATION.md) remains the all-four correctness record.

The runner was checked with four integrity tests covering complete CPU/GPU configuration capture, preservation of benchmark data, refusal to overwrite evidence, wrong actual teams and failed child processes. GPU test executables in this runner test suite are simulated; they do not establish real GPU execution.

## Colab CPU captures - 23 November 2026

A fresh CPU notebook connected and ran a minimal test successfully. The original T4 notebook reported **"No backend with GPU available"**. The CPU connection therefore established a working environment for OpenMP/MPI; this message does not establish the account's exact GPU quota or the reason for unavailable capacity. No new CUDA execution is claimed for this session.

The CPU session rebuilt serial/OpenMP/MPI and captured twelve runs at n=4000000 and 100 steps: each implementation group has its own serial reference and five configurations (1, 2, 4, 8, 16). All checksums and actual team/process counts matched. Sources were reconciled against the repository after LF normalization. The frozen 90-row benchmark dataset retained its original SHA-256; the new single-run times do not replace the repeated performance study.

- [OpenMP log](../results/execution_20261123_colab_cpu/openmp/execution.log) and [metadata](../results/execution_20261123_colab_cpu/openmp/execution.json)
- [MPI log](../results/execution_20261123_colab_cpu/mpi/execution.log) and [metadata](../results/execution_20261123_colab_cpu/mpi/execution.json)
- [Source manifest](../results/execution_20261123_colab_cpu/source-manifest.json)
- [Screenshot capture times, descriptions and hashes](../results/execution_20261123_colab_cpu/screenshots/capture-manifest.json)

The following are original Windows Computer Use screenshots of actual Colab cell outputs. They were saved without cropping, annotation or generated text. Long OpenMP environment lines extend beyond the viewport; the complete lines are preserved in the linked logs. Requested counts, reported actual counts, checksums and validation results are visible across each pair.

### OpenMP

![Actual Colab OpenMP output for threads 1, 2 and 4](../results/execution_20261123_colab_cpu/screenshots/openmp_1_2_4.jpg)

![Actual Colab OpenMP output for threads 4, 8 and 16](../results/execution_20261123_colab_cpu/screenshots/openmp_4_8_16.jpg)

### MPI

![Actual Colab MPI output for processes 1, 2 and 4](../results/execution_20261123_colab_cpu/screenshots/mpi_1_2_4.jpg)

![Actual Colab MPI output for processes 4, 8 and 16](../results/execution_20261123_colab_cpu/screenshots/mpi_4_8_16.jpg)

The CUDA configuration screenshots were completed in the separate 24 November session below. The earlier real-device CUDA tests, repeated benchmark data and combined validation remain independent records.

## Colab CUDA captures - 24 November 2026

A T4 GPU runtime connected successfully. The session verified the source manifest before rebuilding serial and CUDA using the existing Makefile, with CUDA_ARCH=native and --fmad=false. The recorded device was a Tesla T4 (15360 MiB), with NVIDIA driver 580.82.07 and nvcc 13.0.88. All eleven packaged file hashes, including the solver sources and capture helpers, matched the repository after LF normalization.

The capture ran one serial reference and six global-memory CUDA configurations at n=4000000 and 100 steps: 32, 64, 128, 256, 512 and 1024 threads per block. All seven runs matched checksum 196610760.913513. The reported block shapes were 32 x 1 through 32 x 32, with positive finite wall and device-event intervals. These are single executions for evidence; they do not replace the five-repetition benchmark medians or change the report figures. The 90-row benchmark CSV retained SHA-256 b4abd1c530bc74f14ebd3891122e9ae5c89ca5783b4f6273e7bfd75197b2e5b8.

- [CUDA execution log](../results/execution_20261124_colab_cuda/cuda/execution.log) and [metadata](../results/execution_20261124_colab_cuda/cuda/execution.json)
- [GPU/compiler queries and build output](../results/execution_20261124_colab_cuda/build.json)
- [Source manifest](../results/execution_20261124_colab_cuda/source-manifest.json)
- [Screenshot capture times, descriptions and hashes](../results/execution_20261124_colab_cuda/screenshots/capture-manifest.json)

The following two original Windows Computer Use screenshots cover all six actual CUDA configurations, including the serial reference in the first image. They were saved without cropping, annotation or generated text. The complete output is retained in the linked log.

![Actual Colab serial reference and CUDA output for blocks 32, 64 and 128](../results/execution_20261124_colab_cuda/screenshots/cuda_32_64_128.jpg)

![Actual Colab CUDA output for blocks 256, 512 and 1024, overlapping block 128](../results/execution_20261124_colab_cuda/screenshots/cuda_256_512_1024.jpg)

Execution screenshots now cover all required OpenMP/MPI counts and six CUDA block configurations. The demonstration video and its STUDENT.md link remain outstanding.
