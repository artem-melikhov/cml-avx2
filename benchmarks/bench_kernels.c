#define _POSIX_C_SOURCE 200809L

#include "kernels/dispatch.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    MAX_COUNT = 4099,
    ELEMENTS_PER_SAMPLE = 1 << 21,
    DEFAULT_REPEATS = 7,
    MAX_REPEATS = 101
};

typedef double (*reduction_fn)(const double *, const double *, size_t);
typedef void (*axpy_fn)(double *, const double *, double, size_t);

typedef struct {
    const char *name;
    reduction_fn reduction;
    axpy_fn axpy;
} kernel_case;

typedef struct {
    double elapsed_ns;
    double checksum;
} measurement;

static struct timespec now(void)
{
    struct timespec timestamp;
    if (clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return timestamp;
}

static double elapsed_ns(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec) * 1e9 +
           (double)(end.tv_nsec - start.tv_nsec);
}

static measurement measure_reduction(reduction_fn reduction, const double *x,
                                     const double *y, size_t count, size_t calls)
{
    /* Preserve each kernel invocation even if the build enables LTO. */
    reduction_fn volatile run = reduction;
    double checksum = 0.0;
    const struct timespec start = now();
    for (size_t i = 0; i < calls; ++i) {
        checksum += run(x, y, count);
    }
    const struct timespec end = now();
    return (measurement){elapsed_ns(start, end), checksum / (double)calls};
}

static measurement measure_axpy(axpy_fn axpy, const double *x, const double *initial_y,
                                double *y, size_t count, size_t calls)
{
    axpy_fn volatile run = axpy;
    memcpy(y, initial_y, count * sizeof(*y));
    const struct timespec start = now();
    for (size_t i = 0; i < calls; ++i) {
        run(y, x, 0.125, count);
    }
    const struct timespec end = now();

    double checksum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        checksum += y[i];
    }
    return (measurement){elapsed_ns(start, end), checksum};
}

static measurement measure(kernel_case kernel, const double *x, const double *initial_y,
                           double *axpy_y, size_t count, size_t calls)
{
    if (kernel.reduction != NULL) {
        return measure_reduction(kernel.reduction, x, initial_y, count, calls);
    }
    return measure_axpy(kernel.axpy, x, initial_y, axpy_y, count, calls);
}

static int compare_samples(const void *left, const void *right)
{
    const double a = *(const double *)left;
    const double b = *(const double *)right;
    return (a > b) - (a < b);
}

static void benchmark(kernel_case kernel, const double *x, const double *y,
                      double *axpy_y, size_t count, size_t repeats)
{
    const size_t calls = ELEMENTS_PER_SAMPLE / count;
    const measurement warmup = measure(kernel, x, y, axpy_y, count, calls / 10 + 1);
    double samples[MAX_REPEATS];
    double checksum = 0.0;
    for (size_t i = 0; i < repeats; ++i) {
        measurement sample = measure(kernel, x, y, axpy_y, count, calls);
        samples[i] = sample.elapsed_ns / (double)calls;
        checksum += sample.checksum;
    }
    qsort(samples, repeats, sizeof(*samples), compare_samples);
    const double median = (samples[(repeats - 1) / 2] + samples[repeats / 2]) / 2.0;
    printf("%s,%zu,%zu,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.17g,%.17g\n",
           kernel.name, count, sizeof(double), repeats, calls, median,
           samples[0], samples[repeats - 1], median / (double)count,
           checksum / (double)repeats, warmup.checksum);
}

static int usage(const char *name)
{
    fprintf(stderr, "Usage: %s [all|dot|axpy|squared_distance] [repeats: 1-%d]\n",
            name, MAX_REPEATS);
    return EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    if (argc > 3) {
        return usage(argv[0]);
    }

    const char *backend = getenv("CML_BACKEND");
    if (backend != NULL && strcmp(backend, "scalar") != 0 &&
        strcmp(backend, "auto") != 0 && strcmp(backend, "avx2") != 0) {
        fputs("CML_BACKEND must be scalar, auto or avx2.\n", stderr);
        return EXIT_FAILURE;
    }

    const cml_kernels *selected = cml_get_kernels();
    if (backend != NULL && strcmp(backend, "avx2") == 0 &&
        strcmp(selected->name, "avx2") != 0) {
        fputs("The AVX2 backend is unavailable in this build or on this CPU.\n", stderr);
        return EXIT_FAILURE;
    }

    const kernel_case kernels[] = {
        {"dot", selected->dot, NULL},
        {"axpy", NULL, selected->axpy},
        {"squared_distance", selected->squared_distance, NULL}
    };
    const size_t kernel_count = sizeof(kernels) / sizeof(kernels[0]);
    size_t filter = kernel_count;
    if (argc >= 2 && strcmp(argv[1], "all") != 0) {
        filter = 0;
        while (filter < kernel_count && strcmp(argv[1], kernels[filter].name) != 0) {
            ++filter;
        }
        if (filter == kernel_count) {
            return usage(argv[0]);
        }
    }

    size_t repeats = DEFAULT_REPEATS;
    if (argc == 3) {
        char *end;
        errno = 0;
        long parsed = strtol(argv[2], &end, 10);
        if (errno != 0 || end == argv[2] || *end != '\0' || parsed < 1 ||
            parsed > MAX_REPEATS) {
            return usage(argv[0]);
        }
        repeats = (size_t)parsed;
    }

    _Alignas(32) double x_storage[MAX_COUNT + 1];
    _Alignas(32) double y_storage[MAX_COUNT + 1];
    _Alignas(32) double axpy_storage[MAX_COUNT + 1];
    double *x = x_storage + 1;
    double *y = y_storage + 1;
    double *axpy_y = axpy_storage + 1;
    for (size_t i = 0; i < MAX_COUNT; ++i) {
        x[i] = (double)((17 * i + 3) % 67) / 64.0 - 0.5;
        y[i] = (double)((23 * i + 5) % 71) / 64.0 - 0.5;
    }

    const size_t counts[] = {16, 129, MAX_COUNT};
    puts("kernel,count,offset_bytes,repeats,calls_per_sample,median_ns_per_call,"
         "min_ns_per_call,max_ns_per_call,median_ns_per_element,checksum,warmup_checksum");
    for (size_t i = 0; i < kernel_count; ++i) {
        if (filter != kernel_count && filter != i) {
            continue;
        }
        for (size_t j = 0; j < sizeof(counts) / sizeof(counts[0]); ++j) {
            benchmark(kernels[i], x, y, axpy_y, counts[j], repeats);
        }
    }
    return EXIT_SUCCESS;
}
