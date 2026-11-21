# Execution evidence - 21 November 2026

The local CPU capture contains eleven actual executions at n=4000000 and 100 time steps: one serial reference, five OpenMP configurations and five MPI configurations. Every run matched checksum 196610760.913513 and reported the requested actual team/process count. These single runs support execution evidence, not a new performance study.

- [CPU execution log](../results/execution_20261121_wsl/execution.log)
- [CPU outputs, settings, source/binary hashes and hardware metadata](../results/execution_20261121_wsl/execution.json)

OpenMP used PASSIVE waiting with dynamic teams and forced binding disabled. MPI used Open MPI with --oversubscribe --use-hwthread-cpus --bind-to none. Counts were 1, 2, 4, 8 and 16 for both models. Sources were rebuilt with the existing Makefile before capture. The collected source hashes were reconciled after the run.

The 90-row benchmark dataset remained unchanged (SHA-256 b4abd1c530bc74f14ebd3891122e9ae5c89ca5783b4f6273e7bfd75197b2e5b8). No demonstration-run timings enter the report's median performance tables or figures. The earlier [combined validation](VALIDATION.md) remains the all-four correctness record.

The runner was checked with four integrity tests covering complete CPU/GPU configuration capture, preservation of benchmark data, refusal to overwrite evidence, wrong actual teams and failed child processes. GPU test executables in this runner test suite are simulated; they do not establish real GPU execution.

Actual execution screenshots and the demonstration video have not yet been added. Text logs are retained as logs and are not presented as screenshots. New Colab execution records will be indexed after they are returned and audited.
