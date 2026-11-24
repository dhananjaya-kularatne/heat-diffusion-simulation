# AI Usage Declaration

| Date | Tool | Request summary | Assistance used |
|---|---|---|---|
| 2026-11-11 | ChatGPT/Codex | Proposal and serial heat-diffusion baseline. | Proposal wording, serial implementation and reference tests. |
| 2026-11-14 | ChatGPT/Codex | Shared heat model and OpenMP parallelization. | Shared helpers, OpenMP implementation and correctness tests. |
| 2026-11-15 | ChatGPT/Codex | MPI heat-diffusion baseline. | Row distribution, halo exchange and baseline tests. |
| 2026-11-16 | ChatGPT/Codex | MPI validation and build compatibility. | MPI tests and launcher/CI fixes. |
| 2026-11-17 | ChatGPT/Codex | CUDA heat-diffusion implementation. | Shared stencil, CUDA implementation and GPU reference tests. |
| 2026-11-18 | ChatGPT/Codex | CUDA experiments and MPI compatibility. | GPU measurements, validation and MPI launcher fixes. |
| 2026-11-19 | ChatGPT/Codex | CPU performance evaluation. | CPU measurements, wait-policy study and graphs. |
| 2026-11-20 | ChatGPT/Codex | Final verification and reporting. | Checker fixes, validation preparation and report drafting. |
| 2026-11-21 | ChatGPT/Codex | Execution evidence capture. | Capture runner, integrity tests and CPU execution records. |
| 2026-11-23 | ChatGPT/Codex | Colab execution evidence. | CPU connection test, run verification and actual screenshot capture. |
| 2026-11-24 | ChatGPT/Codex | CUDA execution evidence and reflection wording. | GPU capture, evidence verification and student-reviewed reflection drafting. |

## Reflection

AI assistance helped me understand the difference between CPU threads, MPI processes and GPU threads. I learned that the three parallel versions must solve the same heat-diffusion problem before their performance can be compared. The checksum checks helped me see why a faster result is useful only when the answer is correct. I also saw that suggested commands need to match the environment: Bash line continuation caused errors in PowerShell, and MPI launcher settings needed adjustment. The project showed me that a failed CI run can come from the environment rather than the algorithm. I still need more practice explaining synchronization, halo exchanges and the performance graphs. Before the viva, I need to review these parts carefully and practise explaining the code in my own words.
