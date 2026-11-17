/* Shared model for the serial, CPU-parallel and CUDA heat solvers. */
#ifndef SE3082_HEAT_H
#define SE3082_HEAT_H

#include "common.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>

#define HEAT_STEPS 100

typedef struct {
    size_t rows, cols, stride, cells;
    double *first, *second;
} HeatGrid;

/* n counts interior cells exactly; prime n gives a one-row interior. */
static inline void heat_grid_shape(long n, size_t *rows, size_t *cols) {
    long factor = (long)sqrt((double)n);
    while (factor > n / factor) --factor;
    while (factor + 1 <= n / (factor + 1)) ++factor;
    while (n % factor != 0) --factor;
    *rows = (size_t)factor;
    *cols = (size_t)(n / factor);
}

static inline long heat_read_n(int argc, char **argv) {
    long n = 1000000;
    if (argc > 2) {
        fprintf(stderr, "usage: %s [positive-interior-cell-count]\n", argv[0]);
        exit(EXIT_FAILURE);
    }
    if (argc == 2) {
        char *end;
        errno = 0;
        n = strtol(argv[1], &end, 10);
        if (errno == ERANGE || end == argv[1] || *end != '\0' || n <= 0) {
            fprintf(stderr, "n must be a positive integer representable as long\n");
            exit(EXIT_FAILURE);
        }
    }
    return n;
}

static inline HeatGrid heat_grid_create(long n) {
    HeatGrid grid;
    heat_grid_shape(n, &grid.rows, &grid.cols);
    if (grid.rows > SIZE_MAX - 2 || grid.cols > SIZE_MAX - 2) {
        fprintf(stderr, "grid dimensions overflow\n");
        exit(EXIT_FAILURE);
    }
    grid.stride = grid.cols + 2;
    if (grid.rows + 2 > SIZE_MAX / grid.stride) {
        fprintf(stderr, "grid cell count overflow\n");
        exit(EXIT_FAILURE);
    }
    grid.cells = (grid.rows + 2) * grid.stride;
    if (grid.cells > SIZE_MAX / sizeof(double)) {
        fprintf(stderr, "grid allocation size overflow\n");
        exit(EXIT_FAILURE);
    }
    /* Both buffers retain zero-valued physical boundaries at every step. */
    grid.first = (double *)calloc(grid.cells, sizeof(double));
    grid.second = (double *)calloc(grid.cells, sizeof(double));
    if (!grid.first || !grid.second) {
        free(grid.first);
        free(grid.second);
        fprintf(stderr, "cannot allocate two %zux%zu heat grids\n",
                grid.rows + 2, grid.cols + 2);
        exit(EXIT_FAILURE);
    }
    return grid;
}

static inline void heat_grid_initialize(HeatGrid *grid) {
    for (size_t r = 1; r <= grid->rows; ++r) {
        for (size_t c = 1; c <= grid->cols; ++c) {
            const size_t global_index = (r - 1) * grid->cols + (c - 1);
            grid->first[r * grid->stride + c] = (double)(global_index % 100);
        }
    }
}

/* alpha=1/8. Every implementation preserves this per-cell arithmetic order. */
#ifdef __CUDACC__
#define HEAT_HOST_DEVICE __host__ __device__
#else
#define HEAT_HOST_DEVICE
#endif
static HEAT_HOST_DEVICE inline double heat_cell(const double *cur, size_t i,
                                                size_t stride) {
    const double neighbours = ((cur[i - stride] + cur[i + stride])
                                 + cur[i - 1]) + cur[i + 1];
    return 0.5 * cur[i] + 0.125 * neighbours;
}
#undef HEAT_HOST_DEVICE

/* A fixed row-major sum avoids checksum changes from parallel reductions. */
static inline double heat_checksum(const double *cur, size_t rows, size_t cols) {
    const size_t stride = cols + 2;
    double sum = 0.0;
    for (size_t r = 1; r <= rows; ++r)
        for (size_t c = 1; c <= cols; ++c)
            sum += cur[r * stride + c];
    return sum;
}

static inline void heat_grid_destroy(HeatGrid *grid) {
    free(grid->first);
    free(grid->second);
    grid->first = NULL;
    grid->second = NULL;
}

#endif
