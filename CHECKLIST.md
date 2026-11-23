# Pre-Submission Checklist

Tick every box before 27 November 2026. The automated pre-screen checks the starred ones.

## Code
- [x] * `make serial` builds
- [x] * `make openmp` builds
- [x] * `make mpi` builds
- [x] `make cuda` builds (verified on Colab Tesla T4)
- [x] * `src/cuda/main.cu` is committed as a real source file, not only a notebook
- [x] No x86-only code: no `-march=native`, no `<immintrin.h>`, no AVX intrinsics
      (your code is compiled on an ARM64 machine)
- [x] * `make check` passes — all implementations match the serial checksum
- [x] No build artefacts committed (`build/` is gitignored)

## Results
- [x] * `results/timings.csv` exists and has rows for all four implementations
- [x] OpenMP swept over 1, 2, 4, 8, 16 threads
- [x] MPI swept over 1, 2, 4, 8, 16 processes
- [x] CUDA swept over at least 4 block sizes
- [x] * All four PNG graphs present in `results/`
- [x] Actual OpenMP execution screenshots cover 1, 2, 4, 8, 16 threads
- [x] Actual MPI execution screenshots cover 1, 2, 4, 8, 16 processes
- [ ] Actual CUDA execution screenshots cover at least four configurations

## Documents
- [ ] * `STUDENT.md` complete, including the demo video link
- [x] * `PROPOSAL.md` complete (approved; evaluated workload documented)
- [x] * `docs/REPORT.md` and `docs/REPORT.pdf` present: 4 text pages plus 4 figure pages
- [x] * `DEVLOG.md` has entries on at least 8 distinct dates
- [ ] * `AI_USAGE.md` completed (or explicitly states no AI was used)

## Process
- [x] * At least 15 commits, spread over at least 10 distinct days
- [ ] Commit messages describe what changed, not "update"
- [ ] History never force-pushed
- [ ] The `instructors` team still has Read access to this repository

## Viva readiness
- [ ] I can explain any line of my own code without notes
- [ ] I can say why my speedup curve has the shape it has
- [ ] I can name my single biggest bottleneck and the evidence for it
- [ ] If I used Colab, my report says which results came from which machine
