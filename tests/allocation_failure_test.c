#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cml/cml.h>
#include "check.h"

/* Linker interposition affects this executable only, never the public library. */
void *__real_malloc(size_t size);
void *__real_calloc(size_t count, size_t size);
static size_t fail_at;
static size_t allocation_count;
static bool injected;

static bool should_fail(void)
{
    if (fail_at != 0 && ++allocation_count == fail_at) {
        injected = true;
        return true;
    }
    return false;
}

void *__wrap_malloc(size_t size)
{
    return should_fail() ? NULL : __real_malloc(size);
}

void *__wrap_calloc(size_t count, size_t size)
{
    return should_fail() ? NULL : __real_calloc(count, size);
}

static void arm(size_t nth)
{
    allocation_count = 0;
    injected = false;
    fail_at = nth;
}

static void disarm(void)
{
    fail_at = 0;
}

#define FAIL_FIRST(expression) do { \
    arm(1); \
    cml_status status_ = (expression); \
    disarm(); \
    CHECK(injected && status_ == CML_ERROR_OUT_OF_MEMORY); \
} while (0)

static int test_creation(void)
{
    cml_vector *v = NULL;
    cml_matrix *m = NULL;
    cml_linear_regression *l = NULL;
    cml_logistic_regression *g = NULL;
    cml_kmeans *k = NULL;
    CHECK(cml_vector_create(2, &v) == CML_OK);
    CHECK(cml_matrix_create(2, 2, &m) == CML_OK);
    CHECK(cml_linear_regression_create(&l) == CML_OK);
    CHECK(cml_logistic_regression_create(&g) == CML_OK);
    CHECK(cml_kmeans_create(&k) == CML_OK);
    cml_vector *old_v = v;
    cml_matrix *old_m = m;
    cml_linear_regression *old_l = l;
    cml_logistic_regression *old_g = g;
    cml_kmeans *old_k = k;
    FAIL_FIRST(cml_vector_create(3, &v));
    FAIL_FIRST(cml_matrix_create(3, 3, &m));
    FAIL_FIRST(cml_linear_regression_create(&l));
    FAIL_FIRST(cml_logistic_regression_create(&g));
    FAIL_FIRST(cml_kmeans_create(&k));
    CHECK(v == old_v && m == old_m && l == old_l && g == old_g && k == old_k);
    cml_vector_destroy(&v);
    cml_matrix_destroy(&m);
    cml_linear_regression_destroy(&l);
    cml_logistic_regression_destroy(&g);
    cml_kmeans_destroy(&k);
    return EXIT_SUCCESS;
}

static int test_regression(const cml_matrix *x, bool logistic)
{
    cml_vector *y = NULL;
    cml_linear_regression *linear = NULL;
    cml_logistic_regression *logit = NULL;
    const double initial[] = {0, 0, 1, 1};
    const double replacement[] = {1, 1, 0, 0};
    cml_gradient_descent_options options = {0.1, 20, 0};
    CHECK(cml_vector_create(4, &y) == CML_OK);
    CHECK(cml_vector_copy_from(y, initial, 4) == CML_OK);
    if (logistic) {
        CHECK(cml_logistic_regression_create(&logit) == CML_OK);
        CHECK(cml_logistic_regression_fit(logit, x, y, &options, NULL) == CML_OK);
    } else {
        CHECK(cml_linear_regression_create(&linear) == CML_OK);
        CHECK(cml_linear_regression_fit(linear, x, y, &options, NULL) == CML_OK);
    }
    double before[2], before_bias;
    CHECK((logistic
        ? cml_logistic_regression_get_parameters(logit, before, 2, &before_bias)
        : cml_linear_regression_get_parameters(linear, before, 2, &before_bias)) == CML_OK);
    CHECK(cml_vector_copy_from(y, replacement, 4) == CML_OK);
    bool reached_success = false;
    size_t failures = 0;
    for (size_t nth = 1; nth <= 16; ++nth) {
        cml_fit_info info = {12345, CML_STOP_MAX_ITERATIONS};
        arm(nth);
        cml_status status = logistic
            ? cml_logistic_regression_fit(logit, x, y, &options, &info)
            : cml_linear_regression_fit(linear, x, y, &options, &info);
        disarm();
        if (!injected) {
            CHECK(status == CML_OK);
            reached_success = true;
            break;
        }
        ++failures;
        CHECK(status == CML_ERROR_OUT_OF_MEMORY);
        CHECK(info.iterations == 12345 && info.reason == CML_STOP_MAX_ITERATIONS);
        double after[2], after_bias;
        CHECK((logistic
            ? cml_logistic_regression_get_parameters(logit, after, 2, &after_bias)
            : cml_linear_regression_get_parameters(linear, after, 2, &after_bias)) == CML_OK);
        CHECK(memcmp(before, after, sizeof(before)) == 0 && before_bias == after_bias);
    }
    CHECK(reached_success && failures >= 3);
    double out[] = {123, 123, 123, 123};
    int classes[] = {9, 9, 9, 9};
    if (logistic) {
        FAIL_FIRST(cml_logistic_regression_predict_proba(logit, x, out, 4));
        FAIL_FIRST(cml_logistic_regression_predict(logit, x, classes, 4));
    } else {
        FAIL_FIRST(cml_linear_regression_predict(linear, x, out, 4));
    }
    for (size_t i = 0; i < 4; ++i) {
        CHECK(out[i] == 123 && classes[i] == 9);
    }
    cml_linear_regression_destroy(&linear);
    cml_logistic_regression_destroy(&logit);
    cml_vector_destroy(&y);
    return EXIT_SUCCESS;
}

static int test_kmeans(const cml_matrix *x)
{
    cml_kmeans *model = NULL;
    cml_matrix *centers = NULL;
    cml_kmeans_options options = {2, 20, 0, 1729};
    CHECK(cml_kmeans_create(&model) == CML_OK);
    CHECK(cml_kmeans_fit(model, x, &options, NULL) == CML_OK);
    CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
    double before[4], before_inertia;
    CHECK(cml_matrix_copy_to(centers, before, 4) == CML_OK);
    CHECK(cml_kmeans_get_inertia(model, &before_inertia) == CML_OK);
    cml_matrix_destroy(&centers);
    options.clusters = 1;
    size_t failures = 0;
    bool reached_success = false;
    for (size_t nth = 1; nth <= 16; ++nth) {
        cml_fit_info info = {12345, CML_STOP_MAX_ITERATIONS};
        arm(nth);
        cml_status status = cml_kmeans_fit(model, x, &options, &info);
        disarm();
        if (!injected) {
            CHECK(status == CML_OK);
            reached_success = true;
            break;
        }
        ++failures;
        CHECK(status == CML_ERROR_OUT_OF_MEMORY);
        CHECK(info.iterations == 12345 && info.reason == CML_STOP_MAX_ITERATIONS);
        double after[4], after_inertia;
        CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
        CHECK(cml_matrix_rows(centers) == 2 && cml_matrix_columns(centers) == 2);
        CHECK(cml_matrix_copy_to(centers, after, 4) == CML_OK);
        CHECK(cml_kmeans_get_inertia(model, &after_inertia) == CML_OK);
        CHECK(memcmp(before, after, sizeof(before)) == 0 && before_inertia == after_inertia);
        cml_matrix_destroy(&centers);
    }
    CHECK(reached_success && failures >= 4);
    size_t out[] = {9, 9, 9, 9};
    FAIL_FIRST(cml_kmeans_predict(model, x, out, 4));
    for (size_t i = 0; i < 4; ++i) {
        CHECK(out[i] == 9);
    }
    CHECK(cml_matrix_create(1, 1, &centers) == CML_OK);
    cml_matrix *previous = centers;
    FAIL_FIRST(cml_kmeans_get_centers(model, &centers));
    CHECK(centers == previous);
    cml_matrix_destroy(&centers);
    cml_kmeans_destroy(&model);
    return EXIT_SUCCESS;
}

int main(void)
{
    const double values[] = {-2, -1, -1, -2, 1, 2, 2, 1};
    cml_matrix *x = NULL;
    CHECK(cml_matrix_create(4, 2, &x) == CML_OK);
    CHECK(cml_matrix_copy_from(x, values, 8) == CML_OK);
    CHECK(test_creation() == EXIT_SUCCESS);
    CHECK(test_regression(x, false) == EXIT_SUCCESS);
    CHECK(test_regression(x, true) == EXIT_SUCCESS);
    CHECK(test_kmeans(x) == EXIT_SUCCESS);
    cml_matrix_destroy(&x);
    puts("All allocation failure points preserve ownership, outputs and fitted state.");
    return EXIT_SUCCESS;
}
