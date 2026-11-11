/* SE3082 Assignment 03 - MPI IMPLEMENTATION
 *
 * Domain decomposition with halo exchange. Rank 0 reports the result.
 *
 * Things the marker will ask you about:
 *   - how you split the domain and what happens when n is not divisible by size
 *   - why you used Sendrecv (or Isend/Irecv) rather than blocking Send then Recv
 *   - how communication cost grows relative to computation as you add ranks
 */
#include "../common.h"
#include <mpi.h>
#include <string.h>

#define STEPS 100

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    long n = (argc > 1) ? atol(argv[1]) : 1000000;

    /* Block distribution, remainder spread over the first ranks. */
    long base = n / size, rem = n % size;
    long local_n = base + (rank < rem ? 1 : 0);
    long offset  = rank * base + (rank < rem ? rank : rem);

    /* Two halo cells: one each side. */
    double *cur  = calloc((size_t)local_n + 2, sizeof(double));
    double *next = calloc((size_t)local_n + 2, sizeof(double));
    if (!cur || !next) { fprintf(stderr, "alloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

    for (long i = 0; i < local_n; i++) cur[i + 1] = (double)((offset + i) % 100);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = timer_now();

    int left  = (rank == 0)        ? MPI_PROC_NULL : rank - 1;
    int right = (rank == size - 1) ? MPI_PROC_NULL : rank + 1;

    for (int s = 0; s < STEPS; s++) {
        /* Halo exchange. */
        MPI_Sendrecv(&cur[1],           1, MPI_DOUBLE, left,  0,
                     &cur[local_n + 1], 1, MPI_DOUBLE, right, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&cur[local_n],     1, MPI_DOUBLE, right, 1,
                     &cur[0],           1, MPI_DOUBLE, left,  1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        for (long i = 1; i <= local_n; i++) {
            long g = offset + i - 1;
            if (g == 0 || g == n - 1) { next[i] = cur[i]; continue; }
            next[i] = 0.25 * cur[i - 1] + 0.5 * cur[i] + 0.25 * cur[i + 1];
        }
        double *t = cur; cur = next; next = t;
    }

    double local_sum = 0.0, total = 0.0;
    for (long i = 1; i <= local_n; i++) local_sum += cur[i];
    MPI_Reduce(&local_sum, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    double elapsed = timer_now() - t0;
    if (rank == 0) {
        write_result("mpi", total);
        fprintf(stderr, "mpi     n=%ld  procs=%d  time=%.6f s\n", n, size, elapsed);
        log_timing("results/timings.csv", "mpi", size, n, elapsed);
    }
    free(cur); free(next);
    MPI_Finalize();
    return 0;
}
