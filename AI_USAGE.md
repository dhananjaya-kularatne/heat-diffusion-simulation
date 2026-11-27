# AI Usage Declaration

| Date | Tool | Request summary | Assistance used |
|---|---|---|---|
| 2026-11-11 | ChatGPT/Codex | Proposal and serial heat-diffusion baseline. | Helped brainstorm proposal ideas and approaches for the serial baseline and its reference tests. |
| 2026-11-14 | ChatGPT/Codex | Shared heat model and OpenMP parallelization. | Helped generate ideas for structuring the shared helpers and parallelizing the loops with OpenMP. |
| 2026-11-15 | ChatGPT/Codex | MPI heat-diffusion baseline. | Helped explore ideas for distributing rows and exchanging halo rows between processes. |
| 2026-11-16 | ChatGPT/Codex | MPI validation and build compatibility. | Helped identify possible causes of MPI test and launcher/CI problems. |
| 2026-11-17 | ChatGPT/Codex | CUDA heat-diffusion implementation. | Helped generate ideas for a shared stencil and for mapping the grid onto CUDA threads. |
| 2026-11-18 | ChatGPT/Codex | CUDA experiments and MPI compatibility. | Helped plan which GPU measurements to take and how to validate them. |
| 2026-11-19 | ChatGPT/Codex | CPU performance evaluation. | Helped generate ideas for the CPU experiments, the wait-policy study and graph layout. |
| 2026-11-20 | ChatGPT/Codex | Final verification and reporting. | Helped brainstorm a verification checklist and an outline for the report. |
| 2026-11-21 | ChatGPT/Codex | Execution evidence capture. | Helped generate ideas for capturing execution evidence and checking its integrity. |
| 2026-11-23 | ChatGPT/Codex | Colab execution evidence. | Helped plan the steps for running and verifying the experiments on Colab. |
| 2026-11-24 | ChatGPT/Codex | CUDA execution evidence and reflection wording. | Helped plan the GPU evidence capture and gave feedback on my reflection wording. |

## Reflection

AI assistance helped me understand the difference between CPU threads, MPI processes and GPU threads. I learned that the three parallel versions must solve the same heat-diffusion problem before their performance can be compared. The checksum checks helped me see why a faster result is useful only when the answer is correct. I also saw that suggested commands need to match the environment: Bash line continuation caused errors in PowerShell, and MPI launcher settings needed adjustment. The project showed me that a failed CI run can come from the environment rather than the algorithm. I still need more practice explaining synchronization, halo exchanges and the performance graphs. Before the viva, I need to review these parts carefully and practise explaining the code in my own words.
