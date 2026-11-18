/* 2-D heat diffusion: one interior cell per GPU thread, two device buffers. */
#include <cuda_runtime.h>
#include <string.h>
#include "../heat.h"

#ifndef HEAT_CUDA_TILED
#define HEAT_CUDA_TILED 0
#endif

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t error = (call);                                     \
        if (error != cudaSuccess) {                                          \
            fprintf(stderr, "%s failed: %s (%s:%d)\n", #call,                 \
                    cudaGetErrorString(error), __FILE__, __LINE__);           \
            exit(EXIT_FAILURE);                                              \
        }                                                                     \
    } while (0)

typedef struct {
    dim3 grid, block;
    size_t shared_bytes;
} HeatLaunch;

/* The harness varies the total number of threads, not either 2-D dimension. */
static int heat_read_block(int argc, char **argv) {
    if (argc > 3) {
        fprintf(stderr, "usage: %s [positive-interior-cell-count] [block-size]\n",
                argv[0]);
        exit(EXIT_FAILURE);
    }
    long block = 256;
    if (argc == 3) {
        char *end;
        errno = 0;
        block = strtol(argv[2], &end, 10);
        if (errno == ERANGE || end == argv[2] || *end != '\0') block = 0;
    }
    if (block < 32 || block > 1024 || block % 32 != 0) {
        fprintf(stderr, "block size must be a multiple of 32 from 32 to 1024\n");
        exit(EXIT_FAILURE);
    }
    return (int)block;
}

static HeatLaunch heat_launch(size_t rows, size_t cols, int threads,
                              const cudaDeviceProp *device) {
    HeatLaunch launch;
    /* Adjacent lanes access adjacent double values in an interior row. */
    launch.block = dim3(32, (unsigned)threads / 32, 1);
    const size_t grid_x = cols / launch.block.x + (cols % launch.block.x != 0);
    const size_t grid_y = rows / launch.block.y + (rows % launch.block.y != 0);
    if (threads > device->maxThreadsPerBlock ||
        launch.block.x > (unsigned)device->maxThreadsDim[0] ||
        launch.block.y > (unsigned)device->maxThreadsDim[1] ||
        grid_x > (size_t)device->maxGridSize[0] ||
        grid_y > (size_t)device->maxGridSize[1]) {
        fprintf(stderr, "grid or block configuration exceeds CUDA device limits\n");
        exit(EXIT_FAILURE);
    }
    launch.grid = dim3((unsigned)grid_x, (unsigned)grid_y, 1);
    launch.shared_bytes = HEAT_CUDA_TILED
        ? (size_t)(launch.block.x + 2) * (launch.block.y + 2) * sizeof(double) : 0;
    if (launch.shared_bytes > device->sharedMemPerBlock) {
        fprintf(stderr, "tile exceeds shared memory per block\n");
        exit(EXIT_FAILURE);
    }
    return launch;
}

#if HEAT_CUDA_TILED
static __global__ void heat_step(const double *cur, double *next,
                                 size_t rows, size_t cols) {
    extern __shared__ double tile[];
    const size_t width = blockDim.x + 2;
    const size_t height = blockDim.y + 2;
    const size_t row_start = (size_t)blockIdx.y * blockDim.y;
    const size_t col_start = (size_t)blockIdx.x * blockDim.x;
    const size_t thread = (size_t)threadIdx.y * blockDim.x + threadIdx.x;
    const size_t threads = (size_t)blockDim.x * blockDim.y;
    const size_t stride = cols + 2;
    /* Cooperatively load the interior tile and its one-cell halo. */
    for (size_t cell = thread; cell < width * height; cell += threads) {
        const size_t r = row_start + cell / width;
        const size_t c = col_start + cell % width;
        tile[cell] = r <= rows + 1 && c <= cols + 1 ? cur[r * stride + c] : 0.0;
    }
    /* Even threads beyond a partial edge must participate in this barrier. */
    __syncthreads();
    const size_t r = row_start + threadIdx.y + 1;
    const size_t c = col_start + threadIdx.x + 1;
    if (r <= rows && c <= cols) {
        const size_t local = ((size_t)threadIdx.y + 1) * width + threadIdx.x + 1;
        next[r * stride + c] = heat_cell(tile, local, width);
    }
}
#else
static __global__ void heat_step(const double *cur, double *next,
                                 size_t rows, size_t cols) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x + 1;
    const size_t r = (size_t)blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (r <= rows && c <= cols) {
        const size_t stride = cols + 2;
        const size_t i = r * stride + c;
        next[i] = heat_cell(cur, i, stride);
    }
}
#endif

static double *heat_evolve(double *cur, double *next, size_t rows, size_t cols,
                            unsigned steps, HeatLaunch launch,
                            float *device_ms = nullptr) {
    cudaEvent_t start = nullptr, stop = nullptr;
    if (device_ms) {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
    }
    for (unsigned step = 0; step < steps; ++step) {
        /* One stream orders whole-grid updates before the following step. */
        heat_step<<<launch.grid, launch.block, launch.shared_bytes>>>(cur, next, rows, cols);
        CUDA_CHECK(cudaGetLastError());
        double *temporary = cur;
        cur = next;
        next = temporary;
    }
    if (device_ms) CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (device_ms) {
        CUDA_CHECK(cudaEventElapsedTime(device_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    return cur;
}

static double compute(long n, int block, const cudaDeviceProp *device,
                       float *device_ms) {
    HeatGrid host = heat_grid_create(n);
    heat_grid_initialize(&host);
    const HeatLaunch launch = heat_launch(host.rows, host.cols, block, device);
    const size_t bytes = host.cells * sizeof(double);
    double *first, *second;
    CUDA_CHECK(cudaMalloc((void **)&first, bytes));
    CUDA_CHECK(cudaMalloc((void **)&second, bytes));
    CUDA_CHECK(cudaMemcpy(first, host.first, bytes, cudaMemcpyHostToDevice));
    /* Both device buffers must have fixed zero-valued physical boundaries. */
    CUDA_CHECK(cudaMemset(second, 0, bytes));

    const double *final = heat_evolve(first, second, host.rows, host.cols,
                                     HEAT_STEPS, launch, device_ms);
    CUDA_CHECK(cudaMemcpy(host.first, final, bytes, cudaMemcpyDeviceToHost));
    const double checksum = heat_checksum(host.first, host.rows, host.cols);
    CUDA_CHECK(cudaFree(first));
    CUDA_CHECK(cudaFree(second));
    heat_grid_destroy(&host);
    return checksum;
}

int main(int argc, char **argv) {
    const int block = heat_read_block(argc, argv);
    const long n = heat_read_n(argc > 1 ? 2 : argc, argv);
    int device_id;
    cudaDeviceProp device;
    CUDA_CHECK(cudaGetDevice(&device_id));
    CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
    /* Exclude first-use context startup, as MPI timing excludes MPI_Init. */
    CUDA_CHECK(cudaFree(nullptr));
    const char *profile = getenv("HEAT_CUDA_PROFILE");
    const bool profiling = profile && strcmp(profile, "1") == 0;
    float device_ms = 0.0f;

    /* Include allocation, initialization, transfers, updates, checksum, frees. */
    const double start = timer_now();
    const double checksum = compute(n, block, &device, profiling ? &device_ms : nullptr);
    const double elapsed = timer_now() - start;
    write_result("cuda", checksum);
    fprintf(stderr, "cuda    n=%ld  block=%d (%dx%d)  kernel=%s  time=%.6f s\n",
            n, block, 32, block / 32, HEAT_CUDA_TILED ? "tiled" : "global", elapsed);
    if (profiling)
        fprintf(stderr, "cuda_profile kernel_seconds=%.9f\n", (double)device_ms / 1000.0);
    log_timing("results/timings.csv", HEAT_CUDA_TILED ? "cuda_tiled" : "cuda",
               block, n, elapsed);
    return EXIT_SUCCESS;
}
