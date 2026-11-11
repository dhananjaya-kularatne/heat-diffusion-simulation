# Pre-Submission Checklist

Tick every box before 27 November 2026. The automated pre-screen checks the starred ones.

## Code
- [x] * `make serial` builds
- [ ] * `make openmp` builds
- [ ] * `make mpi` builds
- [ ] `make cuda` builds (on Colab if you have no GPU)
- [ ] * `src/cuda/main.cu` is committed as a real source file, not only a notebook
- [ ] No x86-only code: no `-march=native`, no `<immintrin.h>`, no AVX intrinsics
      (your code is compiled on an ARM64 machine)
- [ ] * `make check` passes — all implementations match the serial checksum
- [ ] No build artefacts committed (`build/` is gitignored)

## Results
- [ ] * `results/timings.csv` exists and has rows for all four implementations
- [ ] OpenMP swept over 1, 2, 4, 8, 16 threads
- [ ] MPI swept over 1, 2, 4, 8, 16 processes
- [ ] CUDA swept over at least 4 block sizes
- [ ] * All four PNG graphs present in `results/`

## Documents
- [ ] * `STUDENT.md` complete, including the demo video link
- [ ] * `PROPOSAL.md` complete (was due 17 Nov)
- [ ] * `docs/REPORT.md` or `docs/REPORT.pdf` present, 3–4 pages
- [ ] * `DEVLOG.md` has entries on at least 8 distinct dates
- [ ] * `AI_USAGE.md` completed (or explicitly states no AI was used)

## Process
- [ ] * At least 15 commits, spread over at least 10 distinct days
- [ ] Commit messages describe what changed, not "update"
- [ ] History never force-pushed
- [ ] The `instructors` team still has Read access to this repository

## Viva readiness
- [ ] I can explain any line of my own code without notes
- [ ] I can say why my speedup curve has the shape it has
- [ ] I can name my single biggest bottleneck and the evidence for it
- [ ] If I used Colab, my report says which results came from which machine
