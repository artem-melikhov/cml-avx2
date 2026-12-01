#include <float.h>
#include <math.h>
#include <stdint.h>

#include <cml/cml.h>

#include "check.h"

static int test_iteration_limit_and_errors(void)
{
    const double rows[] = {-3.0, 4.0};
    cml_matrix *features = NULL;
    cml_matrix *wrong_shape = NULL;
    cml_kmeans *model = NULL;
    cml_fit_info info;
    double inertia = -1.0;
    size_t predictions[] = {99, 99, 99};

    CHECK(cml_matrix_create(2, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 2) == CML_OK);
    CHECK(cml_matrix_create(1, 2, &wrong_shape) == CML_OK);
    CHECK(cml_kmeans_create(NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_kmeans_create(&model) == CML_OK);

    cml_matrix *centers = NULL;
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_ERROR_NOT_FITTED);
    CHECK(cml_kmeans_get_centers(model, &centers) == CML_ERROR_NOT_FITTED);
    CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_ERROR_NOT_FITTED);
    CHECK(centers == NULL && inertia == -1.0);

    cml_kmeans_options options = cml_kmeans_default_options();
    options.clusters = 1;
    options.max_iterations = 1;
    options.tolerance = 0.0;
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_OK);
    CHECK(info.iterations == 1 && info.reason == CML_STOP_MAX_ITERATIONS);
    CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
    CHECK(cml_matrix_rows(centers) == 1 && cml_matrix_columns(centers) == 1);
    double center = 0.0;
    CHECK(cml_matrix_get(centers, 0, 0, &center) == CML_OK && center == 0.5);
    CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_OK && inertia == 24.5);
    CHECK(cml_matrix_set(centers, 0, 0, 99.0) == CML_OK);
    cml_matrix_destroy(&centers);

    info = (cml_fit_info){.iterations = 99, .reason = CML_STOP_CONVERGED};
    options.clusters = 0;
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_INVALID_ARGUMENT);
    options.clusters = 3;
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_INVALID_ARGUMENT);
    options.clusters = 1;
    options.max_iterations = 0;
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_INVALID_ARGUMENT);
    options.max_iterations = 1;
    options.tolerance = NAN;
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_INVALID_ARGUMENT);
    options.tolerance = 0.0;

    CHECK(cml_kmeans_predict(model, features, predictions, 1) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_kmeans_predict(model, wrong_shape, predictions, 3) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_matrix_set(features, 1, 0, NAN) == CML_OK);
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_NUMERIC);
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_ERROR_NUMERIC);
    CHECK(cml_matrix_set(features, 1, 0, DBL_MAX) == CML_OK);
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_ERROR_NUMERIC);
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_ERROR_NUMERIC);
    CHECK(info.iterations == 99 && info.reason == CML_STOP_CONVERGED);
    CHECK(predictions[0] == 99 && predictions[1] == 99 && predictions[2] == 99);

    CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
    CHECK(cml_matrix_get(centers, 0, 0, &center) == CML_OK && center == 0.5);
    CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_OK && inertia == 24.5);
    CHECK(cml_matrix_copy_from(features, rows, 2) == CML_OK);
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_OK);
    CHECK(predictions[0] == 0 && predictions[1] == 0 && predictions[2] == 99);

    cml_matrix_destroy(&centers);
    cml_matrix_destroy(&wrong_shape);
    cml_matrix_destroy(&features);
    cml_kmeans_destroy(&model);
    CHECK(model == NULL);
    cml_kmeans_destroy(&model);
    cml_kmeans_destroy(NULL);
    return EXIT_SUCCESS;
}

static int test_two_clusters_and_seed(void)
{
    const double rows[] = {-11.0, -1.0, -9.0, 1.0, 9.0, -1.0, 11.0, 1.0};
    const double new_rows[] = {-12.0, 0.0, 12.0, 0.0, 0.0, 0.0};
    cml_matrix *features = NULL;
    cml_matrix *new_features = NULL;
    cml_matrix *centers = NULL;
    cml_matrix *repeated_centers = NULL;
    cml_kmeans *model = NULL;
    cml_kmeans *repeat = NULL;
    cml_fit_info info;
    cml_fit_info repeated_info;
    size_t training_assignments[4];
    size_t predictions[3];
    double center_values[4];
    double repeated_values[4];
    double inertia = -1.0;

    CHECK(cml_matrix_create(4, 2, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 8) == CML_OK);
    CHECK(cml_kmeans_create(&model) == CML_OK);
    CHECK(cml_kmeans_create(&repeat) == CML_OK);

    cml_kmeans_options options = cml_kmeans_default_options();
    options.clusters = 2;
    options.seed = UINT64_C(1729);
    CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_OK);
    CHECK(cml_kmeans_fit(repeat, features, &options, &repeated_info) == CML_OK);
    CHECK(info.reason == CML_STOP_CONVERGED && repeated_info.reason == info.reason);
    CHECK(info.iterations > 0 && repeated_info.iterations == info.iterations);

    CHECK(cml_kmeans_predict(model, features, training_assignments, 4) == CML_OK);
    CHECK(training_assignments[0] < 2 && training_assignments[2] < 2);
    CHECK(training_assignments[0] == training_assignments[1]);
    CHECK(training_assignments[0] != training_assignments[2]);
    CHECK(training_assignments[2] == training_assignments[3]);
    cml_matrix_destroy(&features);

    CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
    CHECK(cml_kmeans_get_centers(repeat, &repeated_centers) == CML_OK);
    CHECK(cml_matrix_rows(centers) == 2 && cml_matrix_columns(centers) == 2);
    CHECK(cml_matrix_copy_to(centers, center_values, 4) == CML_OK);
    CHECK(cml_matrix_copy_to(repeated_centers, repeated_values, 4) == CML_OK);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(center_values[i] == repeated_values[i]);
    }
    CHECK(center_values[2 * training_assignments[0]] == -10.0);
    CHECK(center_values[2 * training_assignments[2]] == 10.0);
    CHECK(center_values[1] == 0.0 && center_values[3] == 0.0);
    CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_OK && inertia == 8.0);

    CHECK(cml_matrix_create(3, 2, &new_features) == CML_OK);
    CHECK(cml_matrix_copy_from(new_features, new_rows, 6) == CML_OK);
    CHECK(cml_kmeans_predict(model, new_features, predictions, 3) == CML_OK);
    CHECK(predictions[0] == training_assignments[0]);
    CHECK(predictions[1] == training_assignments[2]);
    CHECK(predictions[2] == 0);

    cml_matrix_destroy(&new_features);
    cml_matrix_destroy(&repeated_centers);
    cml_matrix_destroy(&centers);
    cml_kmeans_destroy(&repeat);
    cml_kmeans_destroy(&model);
    return EXIT_SUCCESS;
}

static int test_empty_clusters_and_distinct_initial_rows(void)
{
    const double identical_rows[] = {3.0, 3.0, 3.0};
    const double distinct_rows[] = {-4.0, 0.0, 3.0};
    cml_matrix *features = NULL;
    cml_matrix *centers = NULL;
    cml_kmeans *model = NULL;
    size_t predictions[3];
    double center_values[3];
    double inertia = -1.0;

    CHECK(cml_matrix_create(3, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, identical_rows, 3) == CML_OK);
    CHECK(cml_kmeans_create(&model) == CML_OK);

    cml_kmeans_options options = cml_kmeans_default_options();
    options.clusters = 3;
    options.max_iterations = 1;
    options.tolerance = 0.0;
    CHECK(cml_kmeans_fit(model, features, &options, NULL) == CML_OK);
    CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
    CHECK(cml_matrix_copy_to(centers, center_values, 3) == CML_OK);
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_OK);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(center_values[i] == 3.0 && predictions[i] == 0);
    }
    cml_matrix_destroy(&centers);

    CHECK(cml_matrix_copy_from(features, distinct_rows, 3) == CML_OK);
    CHECK(cml_kmeans_fit(model, features, &options, NULL) == CML_OK);
    CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_OK && inertia == 0.0);
    CHECK(cml_kmeans_predict(model, features, predictions, 3) == CML_OK);
    CHECK(predictions[0] < 3 && predictions[1] < 3 && predictions[2] < 3);
    CHECK(predictions[0] != predictions[1] && predictions[0] != predictions[2]);
    CHECK(predictions[1] != predictions[2]);

    cml_matrix_destroy(&features);
    cml_kmeans_destroy(&model);
    return EXIT_SUCCESS;
}

static int test_final_assignments_at_limit(void)
{
    const double rows[] = {0.0, 2.0, 3.0, 10.0};
    cml_matrix *features = NULL;
    cml_kmeans *model = NULL;
    CHECK(cml_matrix_create(4, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 4) == CML_OK);
    CHECK(cml_kmeans_create(&model) == CML_OK);

    cml_kmeans_options options = cml_kmeans_default_options();
    options.clusters = 2;
    options.max_iterations = 1;
    options.tolerance = 0.0;
    for (uint64_t seed = 0; seed < 8; ++seed) {
        cml_fit_info info;
        cml_matrix *centers = NULL;
        double values[2];
        double inertia = -1.0;
        size_t predictions[4];

        options.seed = seed;
        CHECK(cml_kmeans_fit(model, features, &options, &info) == CML_OK);
        CHECK(info.iterations == 1 && info.reason == CML_STOP_MAX_ITERATIONS);
        CHECK(cml_kmeans_get_centers(model, &centers) == CML_OK);
        CHECK(cml_matrix_copy_to(centers, values, 2) == CML_OK);
        CHECK(cml_kmeans_predict(model, features, predictions, 4) == CML_OK);
        CHECK(cml_kmeans_get_inertia(model, &inertia) == CML_OK);

        double expected_inertia = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            double left = rows[i] - values[0];
            double right = rows[i] - values[1];
            double left_squared = left * left;
            double right_squared = right * right;
            size_t expected = left_squared <= right_squared ? 0 : 1;
            CHECK(predictions[i] == expected);
            expected_inertia += expected == 0 ? left_squared : right_squared;
        }
        CHECK(fabs(inertia - expected_inertia) < 1e-12);
        cml_matrix_destroy(&centers);
    }

    cml_kmeans_destroy(&model);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

int main(void)
{
    if (test_iteration_limit_and_errors() != EXIT_SUCCESS ||
        test_two_clusters_and_seed() != EXIT_SUCCESS ||
        test_empty_clusters_and_distinct_initial_rows() != EXIT_SUCCESS ||
        test_final_assignments_at_limit() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
