/* SE3082 Assignment 03 - CUDA IMPLEMENTATION
 *
 * Block size is argv[2] so the benchmark script can sweep it.
 *
 * Things the marker will ask you about:
 *   - whether your global-memory accesses are coalesced, and how you know
 *   - why you chose that block size, with the measurement that supports it
 *   - whether the HtoD/DtoH copies are included in your reported time (they
 *     should be stated either way) and what that does to your speedup
 */
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define STEPS 100

static inline double timer_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err), __FILE__, __LINE__);             \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

__global__ void stencil(const double *cur, double *next, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == 0 || i == n - 1) { next[i] = cur[i]; return; }
    next[i] = 0.25 * cur[i - 1] + 0.5 * cur[i] + 0.25 * cur[i + 1];
}

int main(int argc, char **argv) {
    long n     = (argc > 1) ? atol(argv[1]) : 1000000;
    int  block = (argc > 2) ? atoi(argv[2]) : 256;

    double *h = (double *)malloc((size_t)n * sizeof(double));
    for (long i = 0; i < n; i++) h[i] = (double)(i % 100);

    double *d_cur, *d_next;
    CUDA_CHECK(cudaMalloc(&d_cur,  (size_t)n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_next, (size_t)n * sizeof(double)));

    double t0 = timer_now();
    CUDA_CHECK(cudaMemcpy(d_cur, h, (size_t)n * sizeof(double), cudaMemcpyHostToDevice));

    int grid = (int)((n + block - 1) / block);
    for (int s = 0; s < STEPS; s++) {
        stencil<<<grid, block>>>(d_cur, d_next, n);
        CUDA_CHECK(cudaGetLastError());
        double *t = d_cur; d_cur = d_next; d_next = t;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h, d_cur, (size_t)n * sizeof(double), cudaMemcpyDeviceToHost));
    double elapsed = timer_now() - t0;

    double sum = 0.0;
    for (long i = 0; i < n; i++) sum += h[i];

    printf("cuda checksum %.6f\n", sum);
    fprintf(stderr, "cuda    n=%ld  block=%d  time=%.6f s\n", n, block, elapsed);

    FILE *f = fopen("results/timings.csv", "a");
    if (f) { fprintf(f, "cuda,%d,%ld,%.6f\n", block, n, elapsed); fclose(f); }

    cudaFree(d_cur); cudaFree(d_next); free(h);
    return 0;
}
