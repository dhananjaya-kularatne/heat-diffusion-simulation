/* Proposed Domain 1 baseline: 2-D heat diffusion with a Jacobi stencil.
 * n is the exact number of INTERIOR cells, not the side length.
 * The closest-to-square integer factorisation determines the rectangle.
 * Boundaries stay at zero; interior cells start at global_index % 100.
 * Keep the template's timing and checksum interfaces for all later versions.
 */
#include "../common.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>

#define STEPS 100

/* Choosing factors preserves every requested cell, including non-square n.
 * Prime n gives a one-row interior surrounded by fixed boundary cells.
 */
static void grid_shape(long n, size_t *rows, size_t *cols) {
    long factor = (long)sqrt((double)n);
    /* Correct any rounding at an integer square root without squaring. */
    while (factor > n / factor) --factor;
    while (factor + 1 <= n / (factor + 1)) ++factor;
    while (n % factor != 0) --factor;
    *rows = (size_t)factor;
    *cols = (size_t)(n / factor);
}

/* Both buffers must already contain the same fixed boundary values.
 * Read only cur throughout a step; swap buffers after all cells are done.
 * The returned pointer identifies the final buffer for odd AND even steps.
 */
static double *heat_evolve(double *cur, double *next, size_t rows,
                           size_t cols, unsigned steps) {
    const size_t stride = cols + 2;
    for (unsigned step = 0; step < steps; ++step) {
        for (size_t r = 1; r <= rows; ++r) {
            for (size_t c = 1; c <= cols; ++c) {
                const size_t i = r * stride + c;
                /* alpha=1/8: u + alpha*(north+south+west+east-4*u).
                 * This weighted form is the arithmetic order to preserve
                 * when implementing OpenMP, MPI and CUDA.
                 */
                const double neighbours = ((cur[i - stride] + cur[i + stride])
                                             + cur[i - 1]) + cur[i + 1];
                next[i] = 0.5 * cur[i] + 0.125 * neighbours;
            }
        }
        double *tmp = cur;
        cur = next;
        next = tmp;
    }
    return cur;
}

static double compute(long n) {
    size_t rows, cols;
    grid_shape(n, &rows, &cols);
    if (rows > SIZE_MAX - 2 || cols > SIZE_MAX - 2) {
        fprintf(stderr, "grid dimensions overflow\n");
        exit(EXIT_FAILURE);
    }
    const size_t stride = cols + 2;
    if (rows + 2 > SIZE_MAX / stride) {
        fprintf(stderr, "grid cell count overflow\n");
        exit(EXIT_FAILURE);
    }
    const size_t cells = (rows + 2) * stride;
    if (cells > SIZE_MAX / sizeof(double)) {
        fprintf(stderr, "grid allocation size overflow\n");
        exit(EXIT_FAILURE);
    }

    /* calloc sets all physical boundary cells to zero in BOTH buffers. */
    double *first = calloc(cells, sizeof(double));
    double *second = calloc(cells, sizeof(double));
    if (!first || !second) {
        free(first);
        free(second);
        fprintf(stderr, "cannot allocate two %zux%zu heat grids\n",
                rows + 2, cols + 2);
        exit(EXIT_FAILURE);
    }
    for (size_t r = 1; r <= rows; ++r) {
        for (size_t c = 1; c <= cols; ++c) {
            const size_t global_index = (r - 1) * cols + (c - 1);
            first[r * stride + c] = (double)(global_index % 100);
        }
    }

    const double *final = heat_evolve(first, second, rows, cols, STEPS);
    /* Fixed row-major summation order is part of the checksum contract. */
    double sum = 0.0;
    for (size_t r = 1; r <= rows; ++r)
        for (size_t c = 1; c <= cols; ++c)
            sum += final[r * stride + c];
    free(first);
    free(second);
    return sum;
}

int main(int argc, char **argv) {
    long n = 1000000;
    if (argc > 2) {
        fprintf(stderr, "usage: %s [positive-interior-cell-count]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (argc == 2) {
        char *end;
        errno = 0;
        n = strtol(argv[1], &end, 10);
        if (errno == ERANGE || end == argv[1] || *end != '\0' || n <= 0) {
            fprintf(stderr, "n must be a positive integer representable as long\n");
            return EXIT_FAILURE;
        }
    }

    double t0 = timer_now();
    double checksum = compute(n);
    double elapsed = timer_now() - t0;

    write_result("serial", checksum);
    fprintf(stderr, "serial  n=%ld  time=%.6f s\n", n, elapsed);
    log_timing("results/timings.csv", "serial", 1, n, elapsed);
    return 0;
}
