/* Domain 1: 2-D heat diffusion with a Jacobi stencil.
 * n is the exact number of interior cells; the boundary is fixed at zero.
 */
#include "../heat.h"

/* Both buffers contain the same fixed boundary values.
 * Buffer swaps occur after completing every cell of the current step.
 */
static double *heat_evolve(double *cur, double *next, size_t rows,
                           size_t cols, unsigned steps) {
    const size_t stride = cols + 2;
    for (unsigned step = 0; step < steps; ++step) {
        for (size_t r = 1; r <= rows; ++r) {
            for (size_t c = 1; c <= cols; ++c) {
                const size_t i = r * stride + c;
                next[i] = heat_cell(cur, i, stride);
            }
        }
        double *tmp = cur;
        cur = next;
        next = tmp;
    }
    return cur;
}

static double compute(long n) {
    HeatGrid grid = heat_grid_create(n);
    heat_grid_initialize(&grid);
    const double *final = heat_evolve(grid.first, grid.second,
                                     grid.rows, grid.cols, HEAT_STEPS);
    double sum = heat_checksum(final, grid.rows, grid.cols);
    heat_grid_destroy(&grid);
    return sum;
}

int main(int argc, char **argv) {
    long n = heat_read_n(argc, argv);
    double t0 = timer_now();
    double checksum = compute(n);
    double elapsed = timer_now() - t0;

    write_result("serial", checksum);
    fprintf(stderr, "serial  n=%ld  time=%.6f s\n", n, elapsed);
    log_timing("results/timings.csv", "serial", 1, n, elapsed);
    return 0;
}
