/* OpenMP 2-D heat diffusion: static row ownership in one persistent team. */
#include "../heat.h"
#include <omp.h>

static double *heat_evolve(double *cur, double *next, size_t rows,
                           size_t cols, unsigned steps, int *team_size) {
    const size_t stride = cols + 2;

    #pragma omp parallel default(none) shared(cur, next, rows, cols, steps, stride, team_size)
    {
        #pragma omp single
        {
            /* Record the real team, which may be smaller than requested. */
            if (team_size != NULL) *team_size = omp_get_num_threads();
        }

        for (unsigned step = 0; step < steps; ++step) {
            #pragma omp for schedule(static)
            for (size_t r = 1; r <= rows; ++r) {
                for (size_t c = 1; c <= cols; ++c) {
                    const size_t i = r * stride + c;
                    next[i] = heat_cell(cur, i, stride);
                }
            }
            /* The for-loop barrier completes every write before the swap. */
            #pragma omp single
            {
                double *tmp = cur;
                cur = next;
                next = tmp;
            }
            /* The single-region barrier publishes the swap to the team. */
        }
    }
    return cur;
}

static double compute(long n, int *team_size) {
    HeatGrid grid = heat_grid_create(n);
    heat_grid_initialize(&grid);
    const double *final = heat_evolve(grid.first, grid.second, grid.rows,
                                     grid.cols, HEAT_STEPS, team_size);
    double sum = heat_checksum(final, grid.rows, grid.cols);
    heat_grid_destroy(&grid);
    return sum;
}

int main(int argc, char **argv) {
    long n = heat_read_n(argc, argv);
    int threads = 1;
    double t0 = timer_now();
    double checksum = compute(n, &threads);
    double elapsed = timer_now() - t0;

    write_result("openmp", checksum);
    fprintf(stderr, "openmp  n=%ld  threads=%d  time=%.6f s\n", n, threads, elapsed);
    log_timing("results/timings.csv", "openmp", threads, n, elapsed);
    return 0;
}
