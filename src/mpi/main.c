/* MPI 2-D heat diffusion: balanced row blocks and two halo rows per rank. */
#include "../heat.h"
#include <limits.h>
#include <mpi.h>

static void mpi_require(int error, const char *operation) {
    if (error != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING];
        int length = 0;
        MPI_Error_string(error, message, &length);
        fprintf(stderr, "%s: %.*s\n", operation, length, message);
        MPI_Abort(MPI_COMM_WORLD, error);
        exit(EXIT_FAILURE);
    }
}

#define MPI_REQUIRE(call) mpi_require((call), #call)

static void mpi_fail(const char *message) {
    fprintf(stderr, "mpi: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

static void *mpi_calloc(size_t count, size_t width) {
    if (count > SIZE_MAX / width) mpi_fail("allocation size overflow");
    void *memory = calloc(count, width);
    if (!memory) mpi_fail("allocation failed");
    return memory;
}

/* Earlier ranks receive one extra row until the remainder is exhausted. */
static void row_partition(size_t rows, int ranks, int rank,
                          size_t *local_rows, size_t *offset) {
    const size_t base = rows / (size_t)ranks;
    const size_t extra = rows % (size_t)ranks;
    const size_t k = (size_t)rank;
    *local_rows = base + (k < extra ? 1 : 0);
    *offset = k * base + (k < extra ? k : extra);
}

static double *heat_evolve(double *cur, double *next, size_t local_rows,
                           size_t cols, unsigned steps, MPI_Comm active) {
    int rank, ranks;
    MPI_REQUIRE(MPI_Comm_rank(active, &rank));
    MPI_REQUIRE(MPI_Comm_size(active, &ranks));
    const size_t stride = cols + 2;
    const int up = rank == 0 ? MPI_PROC_NULL : rank - 1;
    const int down = rank == ranks - 1 ? MPI_PROC_NULL : rank + 1;
    const int columns = (int)cols;

    for (unsigned step = 0; step < steps; ++step) {
        /* Send first row up; receive the lower neighbour's first row. */
        MPI_REQUIRE(MPI_Sendrecv(cur + stride + 1, columns, MPI_DOUBLE, up, 0,
                                cur + (local_rows + 1) * stride + 1,
                                columns, MPI_DOUBLE, down, 0,
                                active, MPI_STATUS_IGNORE));
        /* Send last row down; receive the upper neighbour's last row. */
        MPI_REQUIRE(MPI_Sendrecv(cur + local_rows * stride + 1,
                                columns, MPI_DOUBLE, down, 1,
                                cur + 1, columns, MPI_DOUBLE, up, 1,
                                active, MPI_STATUS_IGNORE));

        for (size_t r = 1; r <= local_rows; ++r) {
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

/* Rank zero returns the checksum. Other world ranks return zero. */
static double compute(long n, int world_rank, int world_ranks, int *active_ranks) {
    /* Legacy MPI_Gatherv uses int counts and displacements. Reject sizes
     * outside that range before allocation or narrowing conversions.
     */
    if ((unsigned long long)n > (unsigned long long)INT_MAX)
        mpi_fail("n exceeds the supported MPI count range");
    size_t rows, cols;
    heat_grid_shape(n, &rows, &cols);
    const size_t stride = cols + 2;
    if (stride > (size_t)INT_MAX || rows + 2 > (size_t)INT_MAX / stride)
        mpi_fail("padded grid exceeds the supported MPI count range");
    const size_t global_cells = (rows + 2) * stride;

    *active_ranks = rows < (size_t)world_ranks ? (int)rows : world_ranks;
    MPI_Comm active;
    const int color = world_rank < *active_ranks ? 0 : MPI_UNDEFINED;
    MPI_REQUIRE(MPI_Comm_split(MPI_COMM_WORLD, color, world_rank, &active));
    /* Idle ranks still join the final world timing reduction in main. */
    if (active == MPI_COMM_NULL) return 0.0;
    MPI_REQUIRE(MPI_Comm_set_errhandler(active, MPI_ERRORS_RETURN));

    int rank, ranks;
    MPI_REQUIRE(MPI_Comm_rank(active, &rank));
    MPI_REQUIRE(MPI_Comm_size(active, &ranks));
    size_t local_rows, offset;
    row_partition(rows, ranks, rank, &local_rows, &offset);
    const size_t local_cells = (local_rows + 2) * stride;
    double *first = (double *)mpi_calloc(local_cells, sizeof(double));
    double *second = (double *)mpi_calloc(local_cells, sizeof(double));

    for (size_t r = 1; r <= local_rows; ++r) {
        for (size_t c = 1; c <= cols; ++c) {
            const size_t global_index = (offset + r - 1) * cols + (c - 1);
            first[r * stride + c] = (double)(global_index % 100);
        }
    }

    double *final = heat_evolve(first, second, local_rows, cols, HEAT_STEPS, active);
    double *gathered = NULL;
    int *counts = NULL, *displacements = NULL;
    if (rank == 0) {
        gathered = (double *)mpi_calloc(global_cells, sizeof(double));
        counts = (int *)mpi_calloc((size_t)ranks, sizeof(int));
        displacements = (int *)mpi_calloc((size_t)ranks, sizeof(int));
        for (int k = 0; k < ranks; ++k) {
            size_t count_rows, row_offset;
            row_partition(rows, ranks, k, &count_rows, &row_offset);
            counts[k] = (int)(count_rows * stride);
            displacements[k] = (int)((row_offset + 1) * stride);
        }
    }
    /* Gather complete owned rows, including fixed side cells but no halos.
     * The global physical top and bottom boundaries remain zero.
     */
    MPI_REQUIRE(MPI_Gatherv(final + stride, (int)(local_rows * stride), MPI_DOUBLE,
                           gathered, counts, displacements, MPI_DOUBLE, 0, active));
    const double sum = rank == 0 ? heat_checksum(gathered, rows, cols) : 0.0;
    free(gathered);
    free(counts);
    free(displacements);
    free(first);
    free(second);
    MPI_REQUIRE(MPI_Comm_free(&active));
    return sum;
}

int main(int argc, char **argv) {
    /* Parse before MPI_Init so malformed input cannot strand peers in a
     * collective while another process exits during argument validation.
     */
    const long n = heat_read_n(argc, argv);
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return EXIT_FAILURE;
    MPI_REQUIRE(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN));
    int rank, ranks, active_ranks;
    MPI_REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    MPI_REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks));

    MPI_REQUIRE(MPI_Barrier(MPI_COMM_WORLD));
    const double t0 = timer_now();
    const double checksum = compute(n, rank, ranks, &active_ranks);
    const double local_elapsed = timer_now() - t0;
    double elapsed = 0.0;
    MPI_REQUIRE(MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE,
                          MPI_MAX, 0, MPI_COMM_WORLD));
    if (rank == 0) {
        write_result("mpi", checksum);
        fprintf(stderr, "mpi     n=%ld  procs=%d  active=%d  time=%.6f s\n",
                n, ranks, active_ranks, elapsed);
        log_timing("results/timings.csv", "mpi", ranks, n, elapsed);
    }
    return MPI_Finalize() == MPI_SUCCESS ? EXIT_SUCCESS : EXIT_FAILURE;
}
