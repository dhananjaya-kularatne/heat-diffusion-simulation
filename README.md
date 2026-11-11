# SE3082 – Assignment 03: Parallelising an Algorithm (OpenMP · MPI · CUDA)

**Your own copy of this template (created in step 0 below) is your submission.** Everything
is marked from what is in that repository and from its commit history. Do not email code,
do not upload ZIPs.

---

## Student details (fill this in first)

Replace each `_____` below, then commit and push. Use the same details in `STUDENT.md`.

| Field | Your entry |
|---|---|
| **Student ID** (index number, e.g. IT24999938) | IT24103431 |
| **Name** (full name) | Kularatne R.A.D |
| **Project category** (your domain number and name, e.g. 3 – Signal and Image Processing) | 1 - Physics Simulation and Computational Modelling |
| **Project name** (the algorithm you are parallelising, e.g. 2-D Convolution with a Gaussian Kernel) | 2-D Heat Diffusion Using a Jacobi Stencil (proposed; awaiting approval) |

Your project category is fixed by your student ID: read it from right to left and the
first digit between 1 and 6 is your domain number (skip 0, 7, 8 and 9). See the brief.

---

## 0. Get your own repository

This repository is a **template**. Do not work in it, clone it or fork it. Your own private
copy, `se3082-a3-<StudentID>`, is created for you **inside the course organisation
`se3082-july`**, and that copy is your submission.

1. Open **https://github.com/se3082-july/start-here** and follow the instructions there:
   enter your student ID on the request form and click **Create**.
2. Within about a minute you will get an invitation email. Accept it, or open
   `https://github.com/se3082-july/se3082-a3-<StudentID>/invitations` and click
   **Accept invitation**.
3. Clone **your** repository, not the template:

```bash
git clone https://github.com/se3082-july/se3082-a3-<StudentID>.git
cd se3082-a3-<StudentID>

# confirm the serial skeleton builds
make serial && ./build/serial 1024

# fill in the Student details table above and STUDENT.md, then make your first commit
git add README.md STUDENT.md
git commit -m "Add student details"
git push
```

Rules:

- Request **once** only. If nothing arrives within 10 minutes, or you entered the wrong
  student ID, contact the module coordinator.
- Work submitted from any other repository (your personal account, a fork, a copy elsewhere)
  **will not be marked**.
- You have write access: you can commit and push, but you cannot delete the repository,
  make it public or add collaborators. This is an individual assignment.
- Make your first commit today, not on the deadline. A repository whose first commit is
  dated the day before the deadline is treated as a process failure (see the brief,
  Part D).

---

## 1. What you must deliver

| # | Deliverable | Where it lives |
|---|---|---|
| 1 | Proposal (Phase 1) | `PROPOSAL.md` |
| 2 | Serial baseline | `src/serial/` |
| 3 | OpenMP implementation | `src/openmp/` |
| 4 | MPI implementation | `src/mpi/` |
| 5 | CUDA implementation | `src/cuda/` |
| 6 | Benchmark results | `results/*.csv` |
| 7 | Graphs | `results/*.png` |
| 8 | Report | `docs/REPORT.md` (or `docs/REPORT.pdf`) |
| 9 | Development log | `DEVLOG.md` |
| 10 | AI usage declaration | `AI_USAGE.md` |
| 11 | Demo / viva video link | `STUDENT.md` |

Nothing else is required. Do not restructure the directories — the automated
marking script looks for these exact paths and a missing path scores zero for
that component.

---

## 2. Building

```bash
make serial     # cc  -O2
make openmp     # cc  -O2 -fopenmp
make mpi        # mpicc -O2
make cuda       # nvcc -O2 -arch=native  (override: make cuda CUDA_ARCH=sm_75)
make all        # everything available on this machine
make clean
```

If you have no local NVIDIA GPU, use **Google Colab** (free T4) for the CUDA part and
say so in your report. AWS is not permitted. See section 3 for the Colab rules.

### How your work is verified

After the deadline every repository is compiled and run centrally on an NVIDIA
DGX Spark. Two things follow from that:

- **It is an ARM64 machine (aarch64), not x86.** Code that only builds on x86 will
  score zero for correctness. Do not use `-march=native`, `<immintrin.h>`, or AVX
  intrinsics. Plain C with OpenMP, MPI and CUDA is portable and will be fine.
- **Only correctness is checked centrally, never speed.** Your performance numbers
  come from *your* hardware and belong in your report. The marking machine has
  unified memory and a different bandwidth profile, so its timings would be
  meaningless for your analysis.

---

## 3. If you develop CUDA on Google Colab

Colab is a **development environment, not a submission format**. Whatever you do
there, the repository must contain `src/cuda/main.cu` as a normal source file.

In Colab, write your kernel out to a file and build it:

```python
%%writefile main.cu
#include <cstdio>
// ... your kernel ...
```

```python
!nvcc -O2 main.cu -o cuda && ./cuda 1000000 256
```

Then copy that `.cu` content into `src/cuda/main.cu` in your clone, commit and push.

- You may also commit the notebook (e.g. `notebooks/cuda_colab.ipynb`) as supporting
  evidence. That is welcome, but it does **not** replace the `.cu` file.
- Keep your CUDA timings from Colab for your report, and state clearly in Part C
  that the CUDA results were measured on a Colab T4 while OpenMP and MPI were
  measured on your own machine. Mixed environments are fine *if you say so*.
- A repository containing only a notebook and no `.cu` file is a submission-
  requirements breach. The markers can usually recover the source, but it will be
  raised at your viva.

## 4. Running the benchmarks

```bash
bash bench/run_benchmarks.sh       # writes results/*.csv
python3 bench/plot_results.py      # writes results/*.png
```

`run_benchmarks.sh` sweeps thread counts, process counts and CUDA block sizes for you
and records wall-clock time in CSV. **You still have to interpret the numbers** — the
script does not write your analysis.

---

## 5. Correctness

Every implementation must reproduce the serial baseline's output.

```bash
make check     # runs all built targets and diffs against serial output
```

`make check` must pass before you submit. The automated pre-screen runs exactly this.

---

## 6. Commit discipline (this is marked)

- Commit **small and often** — a commit per working change, not one giant dump.
- Write real messages: `Add shared-memory tiling to OpenMP kernel`, not `update`.
- Expect **at least 15 meaningful commits spread over at least 10 distinct days**.
- Never force-push or rewrite history on `main`.
- Record what you tried, including what failed, in `DEVLOG.md`.

Your commit graph is evidence of your process. It is read during marking.

---

## 7. Honesty

AI assistance is permitted and must be declared in `AI_USAGE.md` — the tool, what you
asked it, and what you did with the answer. Undeclared AI use, or code you cannot
explain in the viva, is an academic integrity matter.
