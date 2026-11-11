/* SE3082 Assignment 03 - SERIAL BASELINE
 *
 * REPLACE the body of compute() with YOUR approved algorithm.
 * The example here is a 1-D heat stencil purely so the skeleton builds and
 * runs out of the box. Leave the timing harness and output format alone.
 */
#include "../common.h"
#include <string.h>

#define STEPS 100

static double compute(long n) {
    double *cur  = malloc((size_t)n * sizeof(double));
    double *next = malloc((size_t)n * sizeof(double));
    if (!cur || !next) { fprintf(stderr, "alloc failed\n"); exit(1); }

    for (long i = 0; i < n; i++) cur[i] = (double)(i % 100);

    for (int s = 0; s < STEPS; s++) {
        for (long i = 1; i < n - 1; i++)
            next[i] = 0.25 * cur[i - 1] + 0.5 * cur[i] + 0.25 * cur[i + 1];
        next[0] = cur[0];
        next[n - 1] = cur[n - 1];
        double *t = cur; cur = next; next = t;
    }

    double sum = 0.0;
    for (long i = 0; i < n; i++) sum += cur[i];
    free(cur); free(next);
    return sum;
}

int main(int argc, char **argv) {
    long n = (argc > 1) ? atol(argv[1]) : 1000000;

    double t0 = timer_now();
    double checksum = compute(n);
    double elapsed = timer_now() - t0;

    write_result("serial", checksum);
    fprintf(stderr, "serial  n=%ld  time=%.6f s\n", n, elapsed);
    log_timing("results/timings.csv", "serial", 1, n, elapsed);
    return 0;
}
