/* SE3082 Assignment 03 - OpenMP IMPLEMENTATION
 *
 * Thread count comes from OMP_NUM_THREADS so the benchmark script can sweep it.
 * Your parallelisation must produce the SAME checksum as the serial baseline.
 *
 * Things the marker will ask you about:
 *   - which loop you parallelised and why that one
 *   - your scheduling choice (static / dynamic / guided) and the evidence for it
 *   - how you avoided false sharing on the boundary elements
 */
#include "../common.h"
#include <omp.h>
#include <string.h>

#define STEPS 100

static double compute(long n) {
    double *cur  = malloc((size_t)n * sizeof(double));
    double *next = malloc((size_t)n * sizeof(double));
    if (!cur || !next) { fprintf(stderr, "alloc failed\n"); exit(1); }

    /* First-touch initialisation: allocate pages on the thread that will use
       them. On a NUMA machine this alone is worth a large fraction of your
       speedup - explain why in your report. */
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) cur[i] = (double)(i % 100);

    for (int s = 0; s < STEPS; s++) {
        #pragma omp parallel for schedule(static)
        for (long i = 1; i < n - 1; i++)
            next[i] = 0.25 * cur[i - 1] + 0.5 * cur[i] + 0.25 * cur[i + 1];
        next[0] = cur[0];
        next[n - 1] = cur[n - 1];
        double *t = cur; cur = next; next = t;
    }

    double sum = 0.0;
    #pragma omp parallel for reduction(+:sum)
    for (long i = 0; i < n; i++) sum += cur[i];

    free(cur); free(next);
    return sum;
}

int main(int argc, char **argv) {
    long n = (argc > 1) ? atol(argv[1]) : 1000000;
    int threads = omp_get_max_threads();

    double t0 = timer_now();
    double checksum = compute(n);
    double elapsed = timer_now() - t0;

    write_result("openmp", checksum);
    fprintf(stderr, "openmp  n=%ld  threads=%d  time=%.6f s\n", n, threads, elapsed);
    log_timing("results/timings.csv", "openmp", threads, n, elapsed);
    return 0;
}
