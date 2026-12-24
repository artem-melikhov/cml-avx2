#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <cml/cml.h>

#include "kernels/dispatch.h"

#ifdef CML_BENCH_PHASE_PROFILE
#include "profile_phases.h"
#endif

typedef enum {
    LINEAR,
    LOGISTIC,
    KMEANS
} model_kind;

typedef enum {
    FIT,
    PREDICT
} operation_kind;

typedef struct {
    const char *name;
    size_t train_rows;
    size_t predict_rows;
    size_t features;
    size_t clusters;
    size_t predict_batch;
} dataset_shape;

typedef struct {
    model_kind kind;
    cml_linear_regression *linear;
    cml_logistic_regression *logistic;
    cml_kmeans *kmeans;
    cml_gradient_descent_options regression_options;
    cml_kmeans_options cluster_options;
    cml_fit_info info;
} benchmark_model;

static const uint64_t seed = UINT64_C(20261129);
static const char *const model_names[] = {"linear", "logistic", "kmeans"};
static const char *const operation_names[] = {"fit", "predict"};
static const dataset_shape shapes[] = {
    {"small", 256, 256, 16, 4, 32},
    {"large", 8192, 4096, 128, 8, 4}
};

static double uniform_signed(uint64_t *state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    uint64_t bits = (*state * UINT64_C(2685821657736338717)) >> 11;
    return 2.0 * (double)bits * 0x1.0p-53 - 1.0;
}

static cml_status make_features(const dataset_shape *shape, model_kind kind,
                                size_t rows, uint64_t *state, cml_matrix **out,
                                cml_vector *targets)
{
    double *values = malloc(rows * shape->features * sizeof(*values));
    if (values == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    cml_status status = CML_OK;
    for (size_t row = 0; row < rows && status == CML_OK; ++row) {
        double target = 0.25;
        for (size_t col = 0; col < shape->features; ++col) {
            double value = uniform_signed(state);
            if (kind == KMEANS) {
                value *= 0.5;
                if (row % shape->clusters == col % shape->clusters) {
                    value += 2.0;
                }
            } else {
                double weight = 0.04 * ((double)(col % 7) - 3.0);
                target += value * weight;
            }
            values[row * shape->features + col] = value;
        }
        if (targets != NULL) {
            double label = kind == LOGISTIC ? (double)(target >= 0.25) : target;
            status = cml_vector_set(targets, row, label);
        }
    }
    if (status == CML_OK) {
        status = cml_matrix_create(rows, shape->features, out);
    }
    if (status == CML_OK) {
        status = cml_matrix_copy_from(*out, values, rows * shape->features);
    }

    free(values);
    return status;
}

static cml_status create_model(benchmark_model *model, const dataset_shape *shape)
{
#ifdef CML_USE_LBFGS
    const double logistic_rate = 0.0;
#else
    const double logistic_rate = 0.35;
#endif
    model->regression_options = (cml_gradient_descent_options){
        .learning_rate = model->kind == LINEAR ? 0.2 : logistic_rate,
        .max_iterations = 24,
        .gradient_tolerance = 0.0
    };
    model->cluster_options = (cml_kmeans_options){
        .clusters = shape->clusters,
        .max_iterations = 16,
        .tolerance = 0.0,
        .seed = seed
    };
    switch (model->kind) {
    case LINEAR:
        return cml_linear_regression_create(&model->linear);
    case LOGISTIC:
        return cml_logistic_regression_create(&model->logistic);
    case KMEANS:
        return cml_kmeans_create(&model->kmeans);
    }
    return CML_ERROR_INVALID_ARGUMENT;
}

static cml_status fit_model(benchmark_model *model, const cml_matrix *features,
                             const cml_vector *targets)
{
    switch (model->kind) {
    case LINEAR:
        return cml_linear_regression_fit(model->linear, features, targets,
                                         &model->regression_options, &model->info);
    case LOGISTIC:
#ifdef CML_USE_LBFGS
        return cml_logistic_regression_fit_lbfgs(
            model->logistic, features, targets,
            &(cml_lbfgs_options){.max_iterations = model->regression_options.max_iterations,
                                .gradient_tolerance = model->regression_options.gradient_tolerance},
            &model->info);
#else
        return cml_logistic_regression_fit(model->logistic, features, targets,
                                           &model->regression_options, &model->info);
#endif
    case KMEANS:
        return cml_kmeans_fit(model->kmeans, features, &model->cluster_options, &model->info);
    }
    return CML_ERROR_INVALID_ARGUMENT;
}

static cml_status predict_model(benchmark_model *model, const cml_matrix *features,
                                 void *out, size_t capacity)
{
    switch (model->kind) {
    case LINEAR:
        return cml_linear_regression_predict(model->linear, features, out, capacity);
    case LOGISTIC:
        return cml_logistic_regression_predict(model->logistic, features, out, capacity);
    case KMEANS:
        return cml_kmeans_predict(model->kmeans, features, out, capacity);
    }
    return CML_ERROR_INVALID_ARGUMENT;
}

static cml_status fit_checksum(const benchmark_model *model, size_t features, double *out)
{
    if (model->kind == KMEANS) {
        return cml_kmeans_get_inertia(model->kmeans, out);
    }

    double *weights = malloc(features * sizeof(*weights));
    if (weights == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    double bias;
    cml_status status = model->kind == LINEAR
        ? cml_linear_regression_get_parameters(model->linear, weights, features, &bias)
        : cml_logistic_regression_get_parameters(model->logistic, weights, features, &bias);
    if (status == CML_OK) {
        double sum = bias;
        for (size_t i = 0; i < features; ++i) {
            sum += weights[i] * (double)(i + 1);
        }
        *out = sum;
    }

    free(weights);
    return status;
}

static double predict_checksum(model_kind kind, const void *out, size_t count)
{
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double value;
        switch (kind) {
        case LINEAR:
            value = ((const double *)out)[i];
            break;
        case LOGISTIC:
            value = ((const int *)out)[i];
            break;
        case KMEANS:
            value = (double)((const size_t *)out)[i];
            break;
        default:
            return 0.0;
        }
        sum += value * (double)(1 + i % 17);
    }
    return sum;
}

static int compare_doubles(const void *first, const void *second)
{
    double lhs = *(const double *)first;
    double rhs = *(const double *)second;
    return (lhs > rhs) - (lhs < rhs);
}

static bool measure(const dataset_shape *shape, benchmark_model *model,
                    operation_kind operation, const cml_matrix *features,
                    const cml_vector *targets, void *predictions,
                    size_t repeats, size_t batch, bool profile)
{
    double *times = malloc(repeats * sizeof(*times));
    if (times == NULL) {
        fputs("Couldn't allocate timings.\n", stderr);
        return false;
    }

    cml_status status = operation == FIT
        ? fit_model(model, features, targets)
        : predict_model(model, features, predictions, shape->predict_rows);
    bool clock_succeeded = true;
    const bool profiling_started = profile && status == CML_OK;
    if (profiling_started) {
#ifdef CML_BENCH_PHASE_PROFILE
        if (cml_profile_start() != 0) {
            perror("cml_profile_start");
            free(times);
            return false;
        }
#endif
    }

    for (size_t i = 0; i < repeats && status == CML_OK; ++i) {
        struct timespec start, end;
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
            perror("clock_gettime");
            clock_succeeded = false;
            break;
        }
        for (size_t j = 0; j < batch && status == CML_OK; ++j) {
            status = operation == FIT
                ? fit_model(model, features, targets)
                : predict_model(model, features, predictions, shape->predict_rows);
        }
        if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
            perror("clock_gettime");
            clock_succeeded = false;
            break;
        }
        double seconds = (double)(end.tv_sec - start.tv_sec);
        double nanoseconds = (double)(end.tv_nsec - start.tv_nsec);
        times[i] = (seconds * 1000.0 + nanoseconds * 1e-6) / (double)batch;
    }

    if (profiling_started) {
#ifdef CML_BENCH_PHASE_PROFILE
        if (cml_profile_stop() != 0) {
            perror("cml_profile_stop");
            free(times);
            return false;
        }
        if (clock_succeeded && status == CML_OK) {
            cml_profile_print(stderr);
        }
#endif
    }
    if (!clock_succeeded) {
        free(times);
        return false;
    }

    double checksum = 0.0;
    if (status == CML_OK) {
        if (operation == FIT) {
            status = fit_checksum(model, shape->features, &checksum);
        } else {
            checksum = predict_checksum(model->kind, predictions, shape->predict_rows);
        }
    }

    if (status != CML_OK) {
        fprintf(stderr, "%s %s %s failed with status %d.\n", shape->name,
                model_names[model->kind], operation_names[operation], (int)status);
        free(times);
        return false;
    }

    qsort(times, repeats, sizeof(*times), compare_doubles);
    const double median = (times[(repeats - 1) / 2] + times[repeats / 2]) / 2.0;
    const bool clustering = model->kind == KMEANS;
    printf("%s,%s,%s,%zu,%zu,%zu,%zu,%" PRIu64 ",%zu,%.9g,%.9g,%zu,%zu,"
           "%.6f,%.6f,%.6f,%zu,%s,%.17g\n",
           shape->name, model_names[model->kind], operation_names[operation],
           shape->train_rows, shape->predict_rows, shape->features,
           clustering ? model->cluster_options.clusters : 0, seed,
           clustering ? model->cluster_options.max_iterations
                      : model->regression_options.max_iterations,
           clustering ? 0.0 : model->regression_options.learning_rate,
           clustering ? model->cluster_options.tolerance
                      : model->regression_options.gradient_tolerance,
           repeats, batch, median, times[0], times[repeats - 1], model->info.iterations,
           model->info.reason == CML_STOP_CONVERGED ? "converged" : "max_iterations",
           checksum);
    free(times);
    return true;
}

static bool run_workload(const dataset_shape *shape, model_kind kind,
                         bool include_fit, bool include_predict, size_t repeats,
                         size_t batch, bool profile)
{
    benchmark_model model = {.kind = kind};
    cml_matrix *train = NULL;
    cml_matrix *test = NULL;
    cml_vector *targets = NULL;
    void *predictions = NULL;
    uint64_t state = seed;
    bool succeeded = false;

    cml_status status = create_model(&model, shape);
    if (status == CML_OK && kind != KMEANS) {
        status = cml_vector_create(shape->train_rows, &targets);
    }
    if (status == CML_OK) {
        status = make_features(shape, kind, shape->train_rows, &state, &train, targets);
    }
    if (status == CML_OK && include_predict) {
        status = make_features(shape, kind, shape->predict_rows, &state, &test, NULL);
        size_t element_size = kind == LINEAR ? sizeof(double)
            : (kind == LOGISTIC ? sizeof(int) : sizeof(size_t));
        if (status == CML_OK) {
            predictions = malloc(shape->predict_rows * element_size);
            if (predictions == NULL) {
                status = CML_ERROR_OUT_OF_MEMORY;
            }
        }
    }
    if (status == CML_OK && !include_fit) {
        status = fit_model(&model, train, targets);
    }
    if (status != CML_OK) {
        fprintf(stderr, "%s %s setup failed with status %d.\n",
                shape->name, model_names[kind], (int)status);
        goto cleanup;
    }

    if (include_fit && !measure(shape, &model, FIT, train, targets, NULL,
                                repeats, batch == 0 ? 1 : batch, profile)) {
        goto cleanup;
    }
    if (include_predict && !measure(shape, &model, PREDICT, test, NULL, predictions,
                                    repeats, batch == 0 ? shape->predict_batch : batch,
                                    profile)) {
        goto cleanup;
    }
    succeeded = true;

cleanup:
    free(predictions);
    cml_matrix_destroy(&test);
    cml_matrix_destroy(&train);
    cml_vector_destroy(&targets);
    cml_kmeans_destroy(&model.kmeans);
    cml_logistic_regression_destroy(&model.logistic);
    cml_linear_regression_destroy(&model.linear);
    return succeeded;
}

static bool parse_count(const char *text, size_t *out)
{
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }

    errno = 0;
    char *end;
    uintmax_t value = strtoumax(text, &end, 10);
    if (errno != 0 || *end != '\0' || value == 0 || value > SIZE_MAX) {
        return false;
    }
    *out = (size_t)value;
    return true;
}

static bool matches(const char *filter, const char *name)
{
    return strcmp(filter, "all") == 0 || strcmp(filter, name) == 0;
}

int main(int argc, char **argv)
{
    const char *shape_filter = argc > 1 ? argv[1] : "all";
    const char *model_filter = argc > 2 ? argv[2] : "all";
    const char *operation_filter = argc > 3 ? argv[3] : "all";
    const bool include_fit = matches(operation_filter, operation_names[FIT]);
    const bool include_predict = matches(operation_filter, operation_names[PREDICT]);
    const char *profile_env = getenv("CML_BENCH_PROFILE");
    const bool profile = profile_env != NULL && strcmp(profile_env, "1") == 0;
    size_t repeats = 7;
    size_t batch = 0;

    if (argc > 6 ||
        (!matches(shape_filter, shapes[0].name) && !matches(shape_filter, shapes[1].name)) ||
        (!matches(model_filter, model_names[LINEAR]) &&
         !matches(model_filter, model_names[LOGISTIC]) &&
         !matches(model_filter, model_names[KMEANS])) ||
        (!include_fit && !include_predict) ||
        (argc > 4 && !parse_count(argv[4], &repeats)) ||
        repeats > SIZE_MAX / sizeof(double) ||
        (argc > 5 && !parse_count(argv[5], &batch))) {
        fprintf(stderr, "Usage: %s [small|large|all] [linear|logistic|kmeans|all] "
                "[fit|predict|all] [repeats] [batch]\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (profile) {
#ifdef CML_BENCH_PHASE_PROFILE
        if (strcmp(shape_filter, "all") == 0 || strcmp(model_filter, "all") == 0 ||
            (include_fit && include_predict)) {
            fputs("Phase profiling requires selecting one size, one model and one operation.\n",
                  stderr);
            return EXIT_FAILURE;
        }
#else
        fputs("Phase profiling is unavailable in this build.\n", stderr);
        return EXIT_FAILURE;
#endif
    }

    const char *backend = getenv("CML_BACKEND");
    if (backend != NULL && strcmp(backend, "scalar") != 0 &&
        strcmp(backend, "auto") != 0 && strcmp(backend, "avx2") != 0) {
        fputs("CML_BACKEND must be scalar, auto or avx2.\n", stderr);
        return EXIT_FAILURE;
    }
    if (backend != NULL && strcmp(backend, "avx2") == 0 &&
        strcmp(cml_get_kernels()->name, "avx2") != 0) {
        fputs("The AVX2 backend is unavailable in this build or on this CPU.\n", stderr);
        return EXIT_FAILURE;
    }

    puts("size,model,operation,train_rows,predict_rows,features,clusters,seed,"
         "max_iterations,rate,tolerance,repeats,batch,median_ms,min_ms,max_ms,"
         "fit_updates,fit_stop,checksum");
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); ++i) {
        if (!matches(shape_filter, shapes[i].name)) {
            continue;
        }
        for (model_kind kind = LINEAR; kind <= KMEANS; ++kind) {
            if (matches(model_filter, model_names[kind]) &&
                !run_workload(&shapes[i], kind, include_fit, include_predict, repeats, batch,
                              profile)) {
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}
