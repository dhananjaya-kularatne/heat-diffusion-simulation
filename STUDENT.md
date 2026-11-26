# Student Details

- **Full name:** Kularatne R.A.D
- **Index number:** IT24103431
- **Chosen algorithm (project name):** 2-D Heat Diffusion Using a Jacobi Stencil (approved)
- **Problem domain (project category):** 1 - Physics Simulation and Computational Modelling (rightmost digit: 1)
- **Assigned problem size:** n=4000000 interior cells (2000 x 2000), 100 steps is the proposal workload used for evaluation; the approval reply did not separately state a numeric size.
- **Demo / viva video link:** [OpenMP, MPI and CUDA demonstration](https://youtu.be/wAa55_nhxnk)

## Environment used

| | CPU | GPU | OS | Compiler versions |
|---|---|---|---|---|
| Local (WSL 2) | Intel Core Ultra 5 125H; Windows reports 14 physical cores/18 logical processors; WSL exposes 18 logical CPUs | Intel Arc; CUDA measurements use Colab | Windows 11; Ubuntu 24.04.3 LTS (WSL 2, x86_64) | GCC 13.3.0; GNU Make 4.3; Open MPI 4.1.6 |
| Cloud (Colab benchmark) | Intel Xeon @ 2.00 GHz; 2 logical CPUs exposed | Tesla T4; 15360 MiB reported GPU memory | Linux x86_64; kernel 6.6.159+; glibc 2.39 | GCC 13.3.0; nvcc 13.0.88; NVIDIA driver 580.82.07 |
