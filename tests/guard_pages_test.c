#define _GNU_SOURCE
#define _DARWIN_C_SOURCE

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "check.h"
#include "kernels/dispatch.h"
#include "kernels/scalar.h"

typedef struct {
    void *mapping;
    size_t bytes;
    double *values;
} guarded_buffer;

/* The accessible pages are read-only, with inaccessible pages on both sides. */
static int make_buffer(size_t count, bool at_end, size_t page_size, unsigned salt,
                       bool read_only, guarded_buffer *out)
{
    size_t pages = count == 0 ? 1 : (count * sizeof(double) + page_size - 1) / page_size;
    size_t accessible_bytes = pages * page_size;
    size_t bytes = accessible_bytes + 2 * page_size;
    unsigned char *mapping = mmap(NULL, bytes, PROT_NONE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
        perror("mmap");
        return EXIT_FAILURE;
    }
    unsigned char *accessible = mapping + page_size;
    if (mprotect(accessible, accessible_bytes, PROT_READ | PROT_WRITE) != 0) {
        perror("mprotect");
        munmap(mapping, bytes);
        return EXIT_FAILURE;
    }
    double *values = at_end
        ? (double *)(accessible + accessible_bytes - count * sizeof(double))
        : (double *)accessible;
    for (size_t i = 0; i < count; ++i) {
        values[i] = ((double)((i * (17u + salt)) % 103u) - 51.0) / (13.0 + salt);
    }
    if (read_only && mprotect(accessible, accessible_bytes, PROT_READ) != 0) {
        perror("mprotect read-only");
        munmap(mapping, bytes);
        return EXIT_FAILURE;
    }
    *out = (guarded_buffer){mapping, bytes, values};
    return EXIT_SUCCESS;
}

static bool close_enough(double actual, double expected)
{
    return isfinite(actual) && fabs(actual - expected) <= 1e-11 + 1e-12 * fabs(expected);
}

static int check_count(const cml_kernels *kernels, size_t count, size_t page_size)
{
    for (unsigned left_end = 0; left_end < 2; ++left_end) {
        for (unsigned right_end = 0; right_end < 2; ++right_end) {
            guarded_buffer left = {0};
            guarded_buffer right = {0};
            CHECK(make_buffer(count, left_end != 0, page_size, 0, true, &left) == EXIT_SUCCESS);
            if (make_buffer(count, right_end != 0, page_size, 2, true, &right) != EXIT_SUCCESS) {
                munmap(left.mapping, left.bytes);
                return EXIT_FAILURE;
            }
            double expected_dot = cml_dot_scalar(left.values, right.values, count);
            double expected_distance = cml_squared_distance_scalar(left.values, right.values,
                                                                   count);
            double dot = kernels->dot(left.values, right.values, count);
            double distance = kernels->squared_distance(left.values, right.values, count);
            double self_dot = kernels->dot(left.values, left.values, count);
            double expected_self = cml_dot_scalar(left.values, left.values, count);
            double self_distance = kernels->squared_distance(left.values, left.values, count);
            bool correct = close_enough(dot, expected_dot) &&
                close_enough(distance, expected_distance) &&
                close_enough(self_dot, expected_self) && self_distance == 0.0;
            CHECK(munmap(left.mapping, left.bytes) == 0);
            CHECK(munmap(right.mapping, right.bytes) == 0);
            if (!correct) {
                fprintf(stderr, "%s: count %zu, end placement %u/%u\n",
                        kernels->name, count, left_end, right_end);
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}

static int check_axpy_count(const cml_kernels *kernels, size_t count, size_t page_size)
{
    const double scales[] = {0.0, -0.5, 3.0};
    double *expected = malloc((count + 1) * sizeof(*expected));
    CHECK(expected != NULL);
    for (unsigned x_end = 0; x_end < 2; ++x_end) {
        for (unsigned y_end = 0; y_end < 2; ++y_end) {
            for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); ++s) {
                guarded_buffer x = {0}, y = {0};
                CHECK(make_buffer(count, x_end != 0, page_size, 0, true, &x) == EXIT_SUCCESS);
                if (make_buffer(count, y_end != 0, page_size, 2, false, &y) != EXIT_SUCCESS) {
                    munmap(x.mapping, x.bytes);
                    free(expected);
                    return EXIT_FAILURE;
                }
                /* Do not touch even a zero-length protected pointer via memcpy. */
                for (size_t i = 0; i < count; ++i) {
                    expected[i] = y.values[i];
                }
                cml_axpy_scalar(expected, x.values, scales[s], count);
                kernels->axpy(y.values, x.values, scales[s], count);
                for (size_t i = 0; i < count; ++i) {
                    CHECK(close_enough(y.values[i], expected[i]));
                }
                cml_axpy_scalar(expected, expected, scales[s], count);
                kernels->axpy(y.values, y.values, scales[s], count);
                for (size_t i = 0; i < count; ++i) {
                    CHECK(close_enough(y.values[i], expected[i]));
                }
                CHECK(munmap(x.mapping, x.bytes) == 0);
                CHECK(munmap(y.mapping, y.bytes) == 0);
            }
        }
    }
    free(expected);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    CHECK(strcmp(argv[1], "scalar") == 0 || strcmp(argv[1], "avx2") == 0);
    if (strcmp(argv[1], "avx2") == 0 && cml_get_avx2_kernels() == NULL) {
        puts("AVX2 unavailable: guard-page test skipped.");
        return 77;
    }
    const cml_kernels *kernels = cml_get_kernels();
    CHECK(strcmp(kernels->name, argv[1]) == 0);
    long page_size = sysconf(_SC_PAGESIZE);
    CHECK(page_size > 0 && (size_t)page_size % sizeof(double) == 0);
    const size_t lengths[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17,
        31, 32, 33, 63, 64, 65, 127, 128, 129,
        255, 256, 257, 4095, 4096, 4097, 4098, 4099
    };
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        CHECK(check_count(kernels, lengths[i], (size_t)page_size) == EXIT_SUCCESS);
        CHECK(check_axpy_count(kernels, lengths[i], (size_t)page_size) == EXIT_SUCCESS);
    }
    /* Exercise boundaries of the host page as well as the fixed SIMD tails. */
    size_t elements_per_page = (size_t)page_size / sizeof(double);
    for (size_t tail = 0; tail < 8 && tail < elements_per_page; ++tail) {
        CHECK(check_count(kernels, elements_per_page - tail, (size_t)page_size) == EXIT_SUCCESS);
        CHECK(check_axpy_count(kernels, elements_per_page - tail, (size_t)page_size) == EXIT_SUCCESS);
    }
    printf("%s guard pages: reductions and axpy, zero length, SIMD tails, page boundaries, "
           "read-only inputs and exact aliasing passed.\n",
           kernels->name);
    return EXIT_SUCCESS;
}
