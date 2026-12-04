#include <cml/kmeans.h>

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "data_internal.h"
#include "linalg.h"
#include "profile_phases.h"

struct cml_kmeans {
    cml_matrix *centers;
    double inertia;
};

static uint64_t next_random(uint64_t *state)
{
    /* SplitMix64 uses all seed values, including zero. */
    *state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t value = *state;
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static size_t random_below(uint64_t *state, uint64_t bound)
{
    uint64_t limit = (UINT64_MAX - bound + 1) % bound;
    uint64_t value;
    do {
        value = next_random(state);
    } while (value < limit);
    return (size_t)(value % bound);
}

static void initialize_centers(const cml_matrix *features, cml_matrix *centers,
                               uint64_t seed, size_t *labels)
{
    /* Reuse the label buffer for a partial Fisher–Yates shuffle of row indices. */
    for (size_t i = 0; i < features->rows; ++i) {
        labels[i] = i;
    }
    for (size_t i = 0; i < centers->rows; ++i) {
        size_t slot = i + random_below(&seed, features->rows - i);
        size_t row = labels[slot];
        labels[slot] = labels[i];
        labels[i] = row;
        memcpy(centers->data + i * centers->columns,
               features->data + row * features->columns,
               features->columns * sizeof(double));
    }
    for (size_t i = 0; i < features->rows; ++i) {
        labels[i] = SIZE_MAX;
    }
}

static cml_status assign_clusters(const cml_kernels *kernels,
                                  const cml_matrix *features, const cml_matrix *centers,
                                  size_t *labels, bool *changed, double *inertia)
{
    CML_PROFILE_BEGIN();
    bool any_change = false;
    double total = 0.0;

    for (size_t i = 0; i < features->rows; ++i) {
        const double *row = features->data + i * features->columns;
        size_t best = 0;
        double best_distance = INFINITY;
        for (size_t j = 0; j < centers->rows; ++j) {
            const double *center = centers->data + j * centers->columns;
            double distance = kernels->squared_distance(row, center, features->columns);
            if (distance < best_distance) {
                best_distance = distance;
                best = j;
            }
        }
        if (!isfinite(best_distance)) {
            return CML_ERROR_NUMERIC;
        }

        if (changed != NULL && labels[i] != best) {
            any_change = true;
        }
        labels[i] = best;
        if (inertia != NULL) {
            total += best_distance;
        }
    }

    if (inertia != NULL) {
        if (!isfinite(total)) {
            return CML_ERROR_NUMERIC;
        }
        *inertia = total;
    }
    if (changed != NULL) {
        *changed = any_change;
    }
    CML_PROFILE_END(CML_PROFILE_ASSIGN);
    return CML_OK;
}

static cml_status update_centers(const cml_matrix *centers, cml_matrix *next,
                                 const size_t *counts, double tolerance, bool *stable)
{
    *stable = true;
    for (size_t i = 0; i < centers->rows; ++i) {
        const double *previous = centers->data + i * centers->columns;
        double *current = next->data + i * next->columns;
        if (counts[i] == 0) {
            memcpy(current, previous, centers->columns * sizeof(double));
            continue;
        }

        const double count = (double)counts[i];
        double movement = 0.0;
        for (size_t j = 0; j < centers->columns; ++j) {
            current[j] /= count;
            if (!isfinite(current[j])) {
                return CML_ERROR_NUMERIC;
            }
            if (*stable) {
                movement = hypot(movement, current[j] - previous[j]);
                *stable = movement <= tolerance;
            }
        }
    }
    return CML_OK;
}

cml_status cml_kmeans_create(cml_kmeans **out)
{
    if (out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_kmeans *model = malloc(sizeof(*model));
    if (model == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    *model = (cml_kmeans){0};
    *out = model;
    return CML_OK;
}

void cml_kmeans_destroy(cml_kmeans **model)
{
    if (model == NULL || *model == NULL) {
        return;
    }

    cml_matrix_destroy(&(*model)->centers);
    free(*model);
    *model = NULL;
}

cml_kmeans_options cml_kmeans_default_options(void)
{
    return (cml_kmeans_options){
        .clusters = 2,
        .max_iterations = 300,
        .tolerance = 1e-4,
        .seed = 0
    };
}

cml_status cml_kmeans_fit(cml_kmeans *model, const cml_matrix *features,
                          const cml_kmeans_options *options, cml_fit_info *info)
{
    if (model == NULL || features == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_kmeans_options settings = options == NULL ? cml_kmeans_default_options() : *options;
    if (settings.clusters == 0 || settings.clusters > features->rows ||
        settings.max_iterations == 0 || !isfinite(settings.tolerance) ||
        settings.tolerance < 0.0) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    if (features->rows > SIZE_MAX / sizeof(size_t)) {
        return CML_ERROR_OVERFLOW;
    }
    for (size_t i = 0; i < features->rows * features->columns; ++i) {
        if (!isfinite(features->data[i])) {
            return CML_ERROR_NUMERIC;
        }
    }

    cml_matrix *centers = NULL;
    cml_matrix *next = NULL;
    size_t *labels = NULL;
    size_t *counts = NULL;
    cml_fit_info result = {.iterations = 0, .reason = CML_STOP_MAX_ITERATIONS};
    double inertia;

    cml_status status = cml_matrix_create(settings.clusters, features->columns, &centers);
    if (status != CML_OK) {
        goto cleanup;
    }
    status = cml_matrix_create(settings.clusters, features->columns, &next);
    if (status != CML_OK) {
        goto cleanup;
    }
    labels = malloc(features->rows * sizeof(*labels));
    counts = malloc(settings.clusters * sizeof(*counts));
    if (labels == NULL || counts == NULL) {
        status = CML_ERROR_OUT_OF_MEMORY;
        goto cleanup;
    }

    const cml_kernels *kernels = cml_get_kernels();
    initialize_centers(features, centers, settings.seed, labels);
    while (result.iterations < settings.max_iterations) {
        bool changed;
        status = assign_clusters(kernels, features, centers, labels, &changed, NULL);
        if (status != CML_OK) {
            goto cleanup;
        }
        if (!changed) {
            result.reason = CML_STOP_CONVERGED;
            break;
        }

        cml_cluster_sums(features, labels, next, counts, kernels);
        bool stable;
        status = update_centers(centers, next, counts, settings.tolerance, &stable);
        if (status != CML_OK) {
            goto cleanup;
        }

        cml_matrix *previous = centers;
        centers = next;
        next = previous;
        ++result.iterations;
        if (stable) {
            result.reason = CML_STOP_CONVERGED;
            break;
        }
    }

    status = assign_clusters(kernels, features, centers, labels, NULL, &inertia);
    if (status != CML_OK) {
        goto cleanup;
    }

    cml_matrix_destroy(&model->centers);
    model->centers = centers;
    model->inertia = inertia;
    centers = NULL;
    if (info != NULL) {
        *info = result;
    }

cleanup:
    free(counts);
    free(labels);
    cml_matrix_destroy(&next);
    cml_matrix_destroy(&centers);
    return status;
}

cml_status cml_kmeans_predict(const cml_kmeans *model, const cml_matrix *features,
                              size_t *out, size_t capacity)
{
    if (model == NULL || features == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (model->centers == NULL) {
        return CML_ERROR_NOT_FITTED;
    }
    if (features->columns != model->centers->columns || capacity < features->rows) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }
    if (features->rows > SIZE_MAX / sizeof(size_t)) {
        return CML_ERROR_OVERFLOW;
    }

    size_t *labels = malloc(features->rows * sizeof(*labels));
    if (labels == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    cml_status status = assign_clusters(cml_get_kernels(), features, model->centers,
                                        labels, NULL, NULL);
    if (status == CML_OK) {
        memcpy(out, labels, features->rows * sizeof(*labels));
    }
    free(labels);
    return status;
}

cml_status cml_kmeans_get_centers(const cml_kmeans *model, cml_matrix **out)
{
    if (model == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (model->centers == NULL) {
        return CML_ERROR_NOT_FITTED;
    }

    const cml_matrix *centers = model->centers;
    cml_matrix *copy = NULL;
    cml_status status = cml_matrix_create(centers->rows, centers->columns, &copy);
    if (status != CML_OK) {
        return status;
    }

    memcpy(copy->data, centers->data, centers->rows * centers->columns * sizeof(double));
    *out = copy;
    return CML_OK;
}

cml_status cml_kmeans_get_inertia(const cml_kmeans *model, double *out)
{
    if (model == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (model->centers == NULL) {
        return CML_ERROR_NOT_FITTED;
    }

    *out = model->inertia;
    return CML_OK;
}
