# SE3082 Assignment 03 — Report

**Name:**  **Index No:**  **Algorithm:**  **Assigned problem size:**

> 3–4 pages, single-spaced, excluding images and graphs. Rename to `REPORT.md`
> (or export `REPORT.pdf`) and keep it in `docs/`.
> Every number you state must come from a CSV in `results/`.

---

## 1. Parallelisation Strategies

### 1.1 OpenMP
_Which loop, which schedule, why. What you did about data locality and false sharing._

### 1.2 MPI
_How you decomposed the domain. What is communicated, when, how often.
How you handled a problem size not divisible by the process count._

### 1.3 CUDA
_Thread/block mapping. Memory accesses and whether they coalesce.
Whether your reported time includes the host↔device transfers — state this explicitly._

---

## 2. Runtime Configuration

| | Model | Cores / SMs | Memory | Notes |
|---|---|---|---|---|
| CPU | | | | |
| GPU | | | | |

**Software:** OS, compiler versions, MPI implementation and version, CUDA toolkit version.
**Problem size used for all reported results:**

---

## 3. Performance Analysis

Insert `results/openmp_scaling.png`, `results/mpi_scaling.png`,
`results/cuda_blocksize.png`, `results/comparison.png`.

| Implementation | Best config | Time (s) | Speedup | Efficiency |
|---|---|---|---|---|
| Serial | — | | 1.00× | — |
| OpenMP | | | | |
| MPI | | | | |
| CUDA | | | | |

Then answer, with evidence:

- **Where does scaling stop, and why?** Name the specific cause — memory bandwidth,
  communication, synchronisation, insufficient work per thread.
- **Is your kernel compute-bound or memory-bound?** How do you know?
- **What is the overhead** of each model (thread creation, halo exchange, PCIe transfer)?
  Quantify at least one.

---

## 4. Comparative Analysis

Which implementation would you choose given unlimited resources, and why?
Be specific to *your* algorithm — a generic "GPUs are faster" answer scores nothing.

---

## 5. Critical Reflection

- What failed before it worked? (Cross-reference your `DEVLOG.md`.)
- What limits scalability that you could not fix?
- What would you optimise next, and what speedup would you expect?
- What did this change about how you think about parallel programming?

---

## 6. References

IEEE format. Include your AI usage — see `AI_USAGE.md`.
