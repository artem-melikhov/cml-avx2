#include <math.h>
#include <stdalign.h>
#include <stdlib.h>
#include <string.h>

#include "check.h"
#include "kernels/dispatch.h"
#include "kernels/scalar.h"

static int close_enough(double actual, double expected)
{
    return isfinite(actual) && fabs(actual - expected) <= 1e-11 + 1e-12 * fabs(expected);
}

static int test_reductions(const cml_kernels *kernels)
{
    enum { MAX_COUNT = 4096, OFFSETS = 4 };
    const size_t lengths[] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        31, 32, 33, 63, 64, 65, 257,
        4089, 4090, 4091, 4092, 4093, 4094, 4095, MAX_COUNT
    };
    alignas(32) double left_storage[MAX_COUNT + OFFSETS];
    alignas(32) double right_storage[MAX_COUNT + OFFSETS];
    for (size_t i = 0; i < MAX_COUNT + OFFSETS; ++i) {
        left_storage[i] = ((double)((i * 17) % 103) - 51.0) / 13.0;
        right_storage[i] = ((double)((i * 29) % 97) - 48.0) / 19.0;
    }

    CHECK(kernels->dot(NULL, NULL, 0) == 0.0);
    CHECK(kernels->squared_distance(NULL, NULL, 0) == 0.0);
    CHECK(kernels->squared_distance(left_storage, left_storage, MAX_COUNT) == 0.0);

    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); ++i) {
        size_t count = lengths[i];
        for (size_t a = 0; a < OFFSETS; ++a) {
            for (size_t b = 0; b < OFFSETS; ++b) {
                const double *left = left_storage + a;
                const double *right = right_storage + b;
                double expected_dot = cml_dot_scalar(left, right, count);
                double expected_distance = cml_squared_distance_scalar(left, right, count);
                double dot = kernels->dot(left, right, count);
                double distance = kernels->squared_distance(left, right, count);

                if (!close_enough(dot, expected_dot) || !close_enough(distance, expected_distance)) {
                    fprintf(stderr, "%s, length %zu, offsets %zu and %zu: "
                            "dot %.17g expected %.17g; distance %.17g expected %.17g\n",
                            kernels->name, count, a, b, dot, expected_dot,
                            distance, expected_distance);
                    return EXIT_FAILURE;
                }
            }
        }
    }
    return EXIT_SUCCESS;
}

static int test_axpy(const cml_kernels *kernels)
{
    const double x[] = {-3.0, 0.0, 2.0};
    double y[] = {99.0, 1.0, -2.0, 3.0, 99.0};
    kernels->axpy(NULL, NULL, 1.0, 0);
    kernels->axpy(y + 1, x, -0.5, 3);
    CHECK(y[0] == 99.0 && y[1] == 2.5 && y[2] == -2.0 && y[3] == 2.0 && y[4] == 99.0);
    kernels->axpy(y + 1, y + 1, 1.0, 3);
    CHECK(y[0] == 99.0 && y[1] == 5.0 && y[2] == -4.0 && y[3] == 4.0 && y[4] == 99.0);
    return EXIT_SUCCESS;
}

static int test_axpy_lengths(const cml_kernels *kernels)
{
    enum { MAX_COUNT = 4099, OFFSETS = 4, STORAGE = MAX_COUNT + 2 * OFFSETS };
    const size_t lengths[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17,
        31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 4098, 4099};
    const double scales[] = {0.0, 1.0, -0.5, 8.0, 1e-30, -1e30};
    alignas(32) double x[STORAGE], initial[STORAGE], actual[STORAGE], expected[STORAGE];
    for (size_t i = 0; i < STORAGE; ++i) {
        x[i] = ((double)((i * 17) % 103) - 51.0) / 13.0;
        initial[i] = ((double)((i * 29) % 97) - 48.0) / 19.0;
    }
    for (size_t n = 0; n < sizeof(lengths) / sizeof(lengths[0]); ++n) {
        size_t count = lengths[n];
        for (size_t a = 0; a < OFFSETS; ++a) {
            for (size_t b = 0; b < OFFSETS; ++b) {
                for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); ++s) {
                    memcpy(actual, initial, sizeof(actual));
                    memcpy(expected, initial, sizeof(expected));
                    cml_axpy_scalar(expected + b, x + a, scales[s], count);
                    kernels->axpy(actual + b, x + a, scales[s], count);
                    for (size_t i = 0; i < STORAGE; ++i) {
                        CHECK(i >= b && i < b + count
                            ? close_enough(actual[i], expected[i]) : actual[i] == expected[i]);
                    }
                    /* Exact aliasing must read each element before overwriting it. */
                    cml_axpy_scalar(expected + b, expected + b, scales[s], count);
                    kernels->axpy(actual + b, actual + b, scales[s], count);
                    for (size_t i = 0; i < STORAGE; ++i) {
                        CHECK(i >= b && i < b + count
                            ? close_enough(actual[i], expected[i]) : actual[i] == expected[i]);
                    }
                }
            }
        }
    }
    /* A zero scale must still perform multiplication, preserving IEEE NaN behavior. */
    const double nonfinite[] = {INFINITY, -INFINITY, NAN, -0.0};
    double y[] = {1.0, 2.0, 3.0, -0.0};
    kernels->axpy(y, nonfinite, 0.0, 4);
    CHECK(isnan(y[0]) && isnan(y[1]) && isnan(y[2]));
    CHECK(y[3] == 0.0 && signbit(y[3]));
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    CHECK(argc <= 2);
    const char *mode = argc == 2 ? argv[1] : "auto";
    CHECK(strcmp(mode, "scalar") == 0 || strcmp(mode, "auto") == 0 ||
          strcmp(mode, "avx2") == 0 || strcmp(mode, "no-avx2") == 0);

    const cml_kernels *avx2 = cml_get_avx2_kernels();
    if (strcmp(mode, "no-avx2") == 0) {
        CHECK(avx2 == NULL);
    }
    const cml_kernels *selected = cml_get_kernels();
    CHECK(selected != NULL && selected->name != NULL);
    const char *expected = avx2 == NULL || strcmp(mode, "scalar") == 0 ? "scalar" : "avx2";
    CHECK(strcmp(selected->name, expected) == 0);
    if (avx2 != NULL && strcmp(expected, "avx2") == 0) {
        CHECK(selected == avx2);
    }

    CHECK(test_reductions(selected) == EXIT_SUCCESS);
    CHECK(test_axpy(selected) == EXIT_SUCCESS);
    CHECK(test_axpy_lengths(selected) == EXIT_SUCCESS);
    if (avx2 == NULL && strcmp(mode, "avx2") == 0) {
        return 77;
    }
    if (strcmp(mode, "no-avx2") == 0) {
        puts("CPU/OS does not expose AVX2: automatic/forced AVX2 request safely selected C.");
    }
    return EXIT_SUCCESS;
}
