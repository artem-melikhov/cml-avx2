#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <cml/cml.h>

#include "check.h"
#include "kernels/dispatch.h"

enum { TRAIN_ROWS = 64, PREDICT_ROWS = 17, MAX_FEATURES = 129, MAX_CLUSTERS = 3 };

/* Model training accumulates more rounding error than a single reduction. */
static bool close_enough(double actual, double expected)
{
    return isfinite(actual) && isfinite(expected) &&
        fabs(actual - expected) <= 1e-10 + 1e-9 * fabs(expected);
}

static double sample(uint64_t *state)
{
    *state = *state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    return ((double)((*state >> 32) % 1024) - 512.0) / 2048.0;
}

static void regression_data(double *values, double *targets, size_t rows,
                             size_t columns, uint64_t seed)
{
    for (size_t row = 0; row < rows; ++row) {
        double first = row % 2 == 0 ? -1.0 : 1.0;
        values[row * columns] = first;
        double target = 0.375 + 0.5 * first;
        for (size_t col = 1; col < columns; ++col) {
            double value = sample(&seed);
            values[row * columns + col] = value;
            target += ((double)(col % 5) - 2.0) / 64.0 * value;
        }
        targets[row] = target;
    }
}

static int matrix_from(const double *values, size_t rows, size_t columns,
                        cml_matrix **out)
{
    CHECK(cml_matrix_create(rows, columns, out) == CML_OK);
    CHECK(cml_matrix_copy_from(*out, values, rows * columns) == CML_OK);
    return EXIT_SUCCESS;
}

static int test_regressions(size_t columns, bool compare)
{
    double training[TRAIN_ROWS * MAX_FEATURES];
    double evaluation[PREDICT_ROWS * MAX_FEATURES];
    double targets[TRAIN_ROWS], expected[PREDICT_ROWS], labels[TRAIN_ROWS];
    double linear_weights[2][MAX_FEATURES], logistic_weights[2][MAX_FEATURES];
    double linear_bias[2], logistic_bias[2];
    double predictions[2][PREDICT_ROWS], probabilities[2][PREDICT_ROWS];
    int classes[2][PREDICT_ROWS];
    cml_fit_info linear_info[2], logistic_info[2];
    cml_matrix *features = NULL, *new_features = NULL;
    cml_vector *values = NULL, *binary_labels = NULL;
    regression_data(training, targets, TRAIN_ROWS, columns, UINT64_C(1729));
    regression_data(evaluation, expected, PREDICT_ROWS, columns, UINT64_C(947));
    for (size_t i = 0; i < TRAIN_ROWS; ++i) {
        labels[i] = (double)(i % 2);
    }
    CHECK(matrix_from(training, TRAIN_ROWS, columns, &features) == EXIT_SUCCESS);
    CHECK(matrix_from(evaluation, PREDICT_ROWS, columns, &new_features) == EXIT_SUCCESS);
    CHECK(cml_vector_create(TRAIN_ROWS, &values) == CML_OK);
    CHECK(cml_vector_copy_from(values, targets, TRAIN_ROWS) == CML_OK);
    CHECK(cml_vector_create(TRAIN_ROWS, &binary_labels) == CML_OK);
    CHECK(cml_vector_copy_from(binary_labels, labels, TRAIN_ROWS) == CML_OK);
    const cml_gradient_descent_options options = {0.2, 40, 0.0};
    unsigned backends = compare ? 2 : 1;
    for (unsigned backend = 0; backend < backends; ++backend) {
        CHECK(setenv("CML_BACKEND", backend == 0 ? "scalar" : "avx2", 1) == 0);
        cml_linear_regression *linear = NULL;
        cml_logistic_regression *logistic = NULL;
        CHECK(cml_linear_regression_create(&linear) == CML_OK);
        CHECK(cml_logistic_regression_create(&logistic) == CML_OK);
        CHECK(cml_linear_regression_fit(linear, features, values, &options,
                                        &linear_info[backend]) == CML_OK);
        CHECK(cml_logistic_regression_fit(logistic, features, binary_labels, &options,
                                          &logistic_info[backend]) == CML_OK);
        CHECK(cml_linear_regression_get_parameters(linear, linear_weights[backend],
                                                   MAX_FEATURES, &linear_bias[backend]) == CML_OK);
        CHECK(cml_logistic_regression_get_parameters(logistic, logistic_weights[backend],
                                                     MAX_FEATURES, &logistic_bias[backend]) == CML_OK);
        CHECK(cml_linear_regression_predict(linear, new_features, predictions[backend],
                                            PREDICT_ROWS) == CML_OK);
        CHECK(cml_logistic_regression_predict_proba(logistic, new_features,
                                                    probabilities[backend], PREDICT_ROWS) == CML_OK);
        CHECK(cml_logistic_regression_predict(logistic, new_features, classes[backend],
                                              PREDICT_ROWS) == CML_OK);
        CHECK(linear_info[backend].iterations == options.max_iterations);
        CHECK(logistic_info[backend].iterations == options.max_iterations);
        CHECK(linear_info[backend].reason == CML_STOP_MAX_ITERATIONS);
        CHECK(logistic_info[backend].reason == CML_STOP_MAX_ITERATIONS);
        double squared_error = 0.0;
        for (size_t i = 0; i < PREDICT_ROWS; ++i) {
            CHECK(isfinite(predictions[backend][i]));
            double difference = predictions[backend][i] - expected[i];
            squared_error += difference * difference;
            CHECK(isfinite(probabilities[backend][i]));
            CHECK(probabilities[backend][i] >= 0.0 && probabilities[backend][i] <= 1.0);
            CHECK(classes[backend][i] == (int)(i % 2));
            CHECK(classes[backend][i] == (probabilities[backend][i] >= 0.5));
        }
        CHECK(squared_error / PREDICT_ROWS < 0.01);
        cml_linear_regression_destroy(&linear);
        cml_logistic_regression_destroy(&logistic);
    }
    if (compare) {
        CHECK(close_enough(linear_bias[1], linear_bias[0]));
        CHECK(close_enough(logistic_bias[1], logistic_bias[0]));
        for (size_t col = 0; col < columns; ++col) {
            CHECK(close_enough(linear_weights[1][col], linear_weights[0][col]));
            CHECK(close_enough(logistic_weights[1][col], logistic_weights[0][col]));
        }
        for (size_t i = 0; i < PREDICT_ROWS; ++i) {
            CHECK(close_enough(predictions[1][i], predictions[0][i]));
            CHECK(close_enough(probabilities[1][i], probabilities[0][i]));
            CHECK(classes[1][i] == classes[0][i]);
        }
    }
    cml_vector_destroy(&binary_labels);
    cml_vector_destroy(&values);
    cml_matrix_destroy(&new_features);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

static size_t nearest(const double *row, const double *centers, size_t clusters,
                       size_t columns, double *distance)
{
    size_t best = 0;
    double best_distance = INFINITY;
    for (size_t cluster = 0; cluster < clusters; ++cluster) {
        double sum = 0.0;
        for (size_t col = 0; col < columns; ++col) {
            double difference = row[col] - centers[cluster * columns + col];
            sum += difference * difference;
        }
        if (sum < best_distance) {
            best = cluster;
            best_distance = sum;
        }
    }
    *distance = best_distance;
    return best;
}

static int test_kmeans(size_t columns, size_t clusters, bool compare)
{
    double training[TRAIN_ROWS * MAX_FEATURES], evaluation[PREDICT_ROWS * MAX_FEATURES];
    double centers[2][MAX_CLUSTERS * MAX_FEATURES], inertia[2];
    size_t training_labels[2][TRAIN_ROWS], labels[2][PREDICT_ROWS];
    cml_fit_info info[2];
    cml_matrix *features = NULL, *new_features = NULL;
    uint64_t seed = UINT64_C(773);
    for (size_t i = 0; i < TRAIN_ROWS; ++i) {
        for (size_t col = 0; col < columns; ++col) {
            training[i * columns + col] = ((double)(i % 3) - 1.0) * 4.0 + sample(&seed);
        }
    }
    for (size_t i = 0; i < PREDICT_ROWS; ++i) {
        for (size_t col = 0; col < columns; ++col) {
            evaluation[i * columns + col] = ((double)(i % 3) - 1.0) * 4.0 + sample(&seed);
        }
    }
    CHECK(matrix_from(training, TRAIN_ROWS, columns, &features) == EXIT_SUCCESS);
    CHECK(matrix_from(evaluation, PREDICT_ROWS, columns, &new_features) == EXIT_SUCCESS);
    const cml_kmeans_options options = {clusters, 50, 1e-12, UINT64_C(1729)};
    unsigned backends = compare ? 2 : 1;
    for (unsigned backend = 0; backend < backends; ++backend) {
        CHECK(setenv("CML_BACKEND", backend == 0 ? "scalar" : "avx2", 1) == 0);
        cml_kmeans *model = NULL;
        cml_matrix *copy = NULL;
        CHECK(cml_kmeans_create(&model) == CML_OK);
        CHECK(cml_kmeans_fit(model, features, &options, &info[backend]) == CML_OK);
        CHECK(info[backend].reason == CML_STOP_CONVERGED);
        CHECK(cml_kmeans_get_centers(model, &copy) == CML_OK);
        CHECK(cml_matrix_rows(copy) == clusters && cml_matrix_columns(copy) == columns);
        CHECK(cml_matrix_copy_to(copy, centers[backend], MAX_CLUSTERS * MAX_FEATURES) == CML_OK);
        CHECK(cml_kmeans_get_inertia(model, &inertia[backend]) == CML_OK);
        CHECK(cml_kmeans_predict(model, features, training_labels[backend], TRAIN_ROWS) == CML_OK);
        CHECK(cml_kmeans_predict(model, new_features, labels[backend], PREDICT_ROWS) == CML_OK);
        double expected_inertia = 0.0;
        for (size_t i = 0; i < TRAIN_ROWS; ++i) {
            double distance;
            size_t expected = nearest(training + i * columns, centers[backend],
                                       clusters, columns, &distance);
            CHECK(training_labels[backend][i] == expected);
            expected_inertia += distance;
        }
        CHECK(close_enough(inertia[backend], expected_inertia));
        for (size_t i = 0; i < PREDICT_ROWS; ++i) {
            double distance;
            CHECK(labels[backend][i] == nearest(evaluation + i * columns, centers[backend],
                                                clusters, columns, &distance));
        }
        /* A converged nonempty center must be the mean of its assigned rows. */
        for (size_t cluster = 0; cluster < clusters; ++cluster) {
            size_t count = 0;
            double sums[MAX_FEATURES] = {0};
            for (size_t i = 0; i < TRAIN_ROWS; ++i) {
                if (training_labels[backend][i] == cluster) {
                    ++count;
                    for (size_t col = 0; col < columns; ++col) {
                        sums[col] += training[i * columns + col];
                    }
                }
            }
            CHECK(count > 0);
            for (size_t col = 0; col < columns; ++col) {
                CHECK(close_enough(centers[backend][cluster * columns + col],
                                   sums[col] / (double)count));
            }
        }
        cml_matrix_destroy(&copy);
        cml_kmeans_destroy(&model);
    }
    if (compare) {
        size_t permutation[MAX_CLUSTERS] = {0};
        bool used[MAX_CLUSTERS] = {false};
        for (size_t left = 0; left < clusters; ++left) {
            bool found = false;
            for (size_t right = 0; right < clusters; ++right) {
                if (used[right]) {
                    continue;
                }
                bool matches = true;
                for (size_t col = 0; col < columns; ++col) {
                    matches = matches && close_enough(centers[1][right * columns + col],
                                                      centers[0][left * columns + col]);
                }
                if (matches) {
                    permutation[left] = right;
                    used[right] = true;
                    found = true;
                    break;
                }
            }
            CHECK(found);
        }
        CHECK(close_enough(inertia[1], inertia[0]));
        CHECK(info[1].iterations == info[0].iterations && info[1].reason == info[0].reason);
        for (size_t i = 0; i < TRAIN_ROWS; ++i) {
            CHECK(permutation[training_labels[0][i]] == training_labels[1][i]);
        }
        for (size_t i = 0; i < PREDICT_ROWS; ++i) {
            CHECK(permutation[labels[0][i]] == labels[1][i]);
        }
    }
    cml_matrix_destroy(&new_features);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

static int test_probability_boundary(bool compare)
{
    double training[4 * MAX_FEATURES] = {0};
    double evaluation[5 * MAX_FEATURES] = {0};
    const double first[] = {-2.0, -1.0, 1.0, 2.0};
    const double inputs[] = {-1e-6, 0.0, 1e-6, -10000.0, 10000.0};
    const double targets[] = {0.0, 0.0, 1.0, 1.0};
    const int expected[] = {0, 1, 1, 0, 1};
    cml_matrix *features = NULL, *new_features = NULL;
    cml_vector *labels = NULL;
    double probabilities[2][5];
    int classes[2][5];
    for (size_t i = 0; i < 4; ++i) {
        training[i * MAX_FEATURES] = first[i];
    }
    for (size_t i = 0; i < 5; ++i) {
        evaluation[i * MAX_FEATURES] = inputs[i];
    }
    CHECK(matrix_from(training, 4, MAX_FEATURES, &features) == EXIT_SUCCESS);
    CHECK(matrix_from(evaluation, 5, MAX_FEATURES, &new_features) == EXIT_SUCCESS);
    CHECK(cml_vector_create(4, &labels) == CML_OK);
    CHECK(cml_vector_copy_from(labels, targets, 4) == CML_OK);
    const cml_gradient_descent_options options = {0.5, 1, 0.0};
    for (unsigned backend = 0; backend < (compare ? 2u : 1u); ++backend) {
        cml_logistic_regression *model = NULL;
        CHECK(setenv("CML_BACKEND", backend == 0 ? "scalar" : "avx2", 1) == 0);
        CHECK(cml_logistic_regression_create(&model) == CML_OK);
        CHECK(cml_logistic_regression_fit(model, features, labels, &options, NULL) == CML_OK);
        CHECK(cml_logistic_regression_predict_proba(model, new_features, probabilities[backend], 5) == CML_OK);
        CHECK(cml_logistic_regression_predict(model, new_features, classes[backend], 5) == CML_OK);
        CHECK(probabilities[backend][0] < 0.5 && probabilities[backend][2] > 0.5);
        CHECK(probabilities[backend][1] == 0.5);
        CHECK(probabilities[backend][3] == 0.0 && probabilities[backend][4] == 1.0);
        for (size_t i = 0; i < 5; ++i) {
            CHECK(classes[backend][i] == expected[i]);
            if (compare && backend == 1) {
                CHECK(close_enough(probabilities[1][i], probabilities[0][i]));
            }
        }
        cml_logistic_regression_destroy(&model);
    }
    cml_vector_destroy(&labels);
    cml_matrix_destroy(&new_features);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    CHECK(argc == 2 && (strcmp(argv[1], "scalar") == 0 || strcmp(argv[1], "compare") == 0));
    bool compare = strcmp(argv[1], "compare") == 0;
    if (compare && cml_get_avx2_kernels() == NULL) {
        puts("AVX2 unavailable: model comparison skipped.");
        return 77;
    }
    const size_t dimensions[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65, 129};
    for (size_t i = 0; i < sizeof(dimensions) / sizeof(dimensions[0]); ++i) {
        CHECK(test_regressions(dimensions[i], compare) == EXIT_SUCCESS);
        CHECK(test_kmeans(dimensions[i], 3, compare) == EXIT_SUCCESS);
    }
    CHECK(test_kmeans(MAX_FEATURES, 1, compare) == EXIT_SUCCESS);
    CHECK(test_probability_boundary(compare) == EXIT_SUCCESS);
    printf("%s: full parameters, predictions, probabilities, centers, labels and inertia passed; "
           "17 feature counts, threshold 0.5 and saturated logits.\n", argv[1]);
    return EXIT_SUCCESS;
}
