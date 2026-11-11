/* SE3082 - shared helpers. You may extend this file, but keep timer_now()
 * and write_result() so the automated checker can read your output. */
#ifndef SE3082_COMMON_H
#define SE3082_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Monotonic wall-clock seconds. Use this for ALL timing. */
static inline double timer_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* Write the final answer so `make check` can diff implementations.
 * Print a SINGLE checksum line, 6 decimal places, nothing else on stdout. */
static inline void write_result(const char *tag, double checksum) {
    printf("%s checksum %.6f\n", tag, checksum);
}

/* Append one benchmark row. config = threads / processes / block size. */
static inline void log_timing(const char *csv_path, const char *impl,
                              int config, long n, double seconds) {
    FILE *f = fopen(csv_path, "a");
    if (!f) return;
    fprintf(f, "%s,%d,%ld,%.6f\n", impl, config, n, seconds);
    fclose(f);
}

#endif
