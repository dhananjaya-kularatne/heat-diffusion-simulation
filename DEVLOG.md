# Development Log

One short entry per working session. This is marked — it is the written half of the
evidence that the work is yours. Record dead ends: they score, they do not lose marks.

---

### YYYY-MM-DD — <what you set out to do>
**Did:**
**Worked:**
**Did not work:**
**Next:**

---

### 2026-11-11 - Repository setup and template inspection
**Did:** With declared AI assistance, cloned the course-issued se3082-july/se3082-a3-IT24103431 repository, read the README, proposal, Makefile, serial skeleton, benchmark harness and CI workflow, and filled student details. Derived Domain 1 from the rightmost digit 1. Proposed 2-D heat diffusion; approval is pending.
**Worked:** The local clone completed and the supplied files were inspected. Documentation changes were checked against the known name and student number.
**Did not work:** The GitHub connector could not read the private repository; cloning with local Git succeeded. No make, C compiler, MPI compiler or CUDA compiler was found on the current PowerShell PATH, so the serial skeleton and make check have not been run. The Makefile uses N=1000000, the benchmark harness uses N=4000000, and the assigned problem size is not stated in STUDENT.md.
**Next:** Review these setup edits, establish a supported build environment, confirm the assigned size, implement and test the proposed serial baseline in this repository, and complete the proposal before requesting approval. Record future code assistance and verification honestly.
