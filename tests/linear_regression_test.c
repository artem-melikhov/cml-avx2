#include <float.h>
#include <math.h>

#include <cml/cml.h>

#include "check.h"

static int test_multifeature_fit(void)
{
    const double training_rows[] = {-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0};
    const double training_targets[] = {2.5, -3.5, 6.5, 0.5};
    const double new_rows[] = {2.0, 4.0, -2.0, -3.0, 0.0, 0.0};
    cml_matrix *features = NULL;
    cml_matrix *new_features = NULL;
    cml_vector *targets = NULL;
    cml_linear_regression *model = NULL;
    cml_fit_info info;
    double weights[] = {0.0, 0.0};
    double bias = 0.0;
    double predictions[] = {0.0, 0.0, 0.0, 99.0};

    CHECK(cml_matrix_create(4, 2, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, training_rows, 8) == CML_OK);
    CHECK(cml_vector_create(4, &targets) == CML_OK);
    CHECK(cml_vector_copy_from(targets, training_targets, 4) == CML_OK);
    CHECK(cml_linear_regression_create(&model) == CML_OK);

    const cml_gradient_descent_options options = {
        .learning_rate = 0.25,
        .max_iterations = 500,
        .gradient_tolerance = 1e-10
    };
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) == CML_OK);
    CHECK(info.reason == CML_STOP_CONVERGED);
    CHECK(info.iterations > 0 && info.iterations < options.max_iterations);
    CHECK(cml_linear_regression_get_parameters(model, weights, 2, &bias) == CML_OK);
    CHECK(fabs(weights[0] - 2.0) < 1e-9);
    CHECK(fabs(weights[1] + 3.0) < 1e-9);
    CHECK(fabs(bias - 1.5) < 1e-9);

    cml_matrix_destroy(&features);
    cml_vector_destroy(&targets);
    CHECK(cml_matrix_create(3, 2, &new_features) == CML_OK);
    CHECK(cml_matrix_copy_from(new_features, new_rows, 6) == CML_OK);
    CHECK(cml_linear_regression_predict(model, new_features, predictions, 4) == CML_OK);
    CHECK(fabs(predictions[0] + 6.5) < 1e-9);
    CHECK(fabs(predictions[1] - 6.5) < 1e-9);
    CHECK(fabs(predictions[2] - 1.5) < 1e-9);
    CHECK(predictions[3] == 99.0);

    cml_matrix_destroy(&new_features);
    cml_linear_regression_destroy(&model);
    CHECK(model == NULL);
    cml_linear_regression_destroy(&model);
    cml_linear_regression_destroy(NULL);
    return EXIT_SUCCESS;
}

static int test_stop_conditions(void)
{
    const double rows[] = {-1.0, 1.0};
    const double values[] = {1.0, 5.0};
    cml_matrix *features = NULL;
    cml_vector *targets = NULL;
    cml_linear_regression *model = NULL;
    cml_fit_info info;
    double weight = 99.0;
    double bias = 99.0;

    CHECK(cml_matrix_create(2, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 2) == CML_OK);
    CHECK(cml_vector_create(2, &targets) == CML_OK);
    CHECK(cml_linear_regression_create(&model) == CML_OK);

    CHECK(cml_linear_regression_fit(model, features, targets, NULL, &info) == CML_OK);
    CHECK(info.iterations == 0 && info.reason == CML_STOP_CONVERGED);
    CHECK(cml_linear_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(weight == 0.0 && bias == 0.0);

    CHECK(cml_vector_copy_from(targets, values, 2) == CML_OK);
    cml_gradient_descent_options options = cml_linear_regression_default_options();
    options.learning_rate = 0.5;
    options.max_iterations = 1;
    options.gradient_tolerance = 0.0;
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) == CML_OK);
    CHECK(info.iterations == 1 && info.reason == CML_STOP_MAX_ITERATIONS);
    CHECK(cml_linear_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(weight == 1.0 && bias == 1.5);

    CHECK(cml_linear_regression_fit(model, features, targets, &options, NULL) == CML_OK);
    CHECK(cml_linear_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(weight == 1.0 && bias == 1.5);

    options.learning_rate = 1.0;
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) == CML_OK);
    CHECK(info.iterations == 1 && info.reason == CML_STOP_CONVERGED);
    CHECK(cml_linear_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(weight == 2.0 && bias == 3.0);

    cml_linear_regression_destroy(&model);
    cml_vector_destroy(&targets);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

static int test_errors_preserve_state(void)
{
    const double rows[] = {-1.0, 1.0};
    const double values[] = {1.0, 5.0};
    const double large_targets[] = {DBL_MAX, DBL_MAX};
    cml_matrix *features = NULL;
    cml_matrix *wrong_shape = NULL;
    cml_vector *targets = NULL;
    cml_linear_regression *model = NULL;
    cml_fit_info info = {.iterations = 99, .reason = CML_STOP_MAX_ITERATIONS};
    double weight = 99.0;
    double bias = 99.0;
    double predictions[] = {99.0, 99.0};

    CHECK(cml_matrix_create(2, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 2) == CML_OK);
    CHECK(cml_matrix_create(1, 2, &wrong_shape) == CML_OK);
    CHECK(cml_vector_create(2, &targets) == CML_OK);
    CHECK(cml_vector_copy_from(targets, values, 2) == CML_OK);
    CHECK(cml_linear_regression_create(NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_linear_regression_create(&model) == CML_OK);
    CHECK(cml_linear_regression_predict(model, features, predictions, 2) ==
          CML_ERROR_NOT_FITTED);
    CHECK(cml_linear_regression_get_parameters(model, &weight, 1, &bias) ==
          CML_ERROR_NOT_FITTED);
    CHECK(weight == 99.0 && bias == 99.0);

    cml_gradient_descent_options options = {
        .learning_rate = 1.0,
        .max_iterations = 1,
        .gradient_tolerance = 0.0
    };
    CHECK(cml_linear_regression_fit(model, features, targets, &options, NULL) == CML_OK);
    CHECK(cml_linear_regression_fit(model, wrong_shape, targets, &options, &info) ==
          CML_ERROR_DIMENSION_MISMATCH);
    options.learning_rate = INFINITY;
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_INVALID_ARGUMENT);
    options.learning_rate = 1.0;
    options.max_iterations = 0;
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_INVALID_ARGUMENT);
    options.max_iterations = 1;
    options.gradient_tolerance = NAN;
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_INVALID_ARGUMENT);
    options.gradient_tolerance = 0.0;

    CHECK(cml_matrix_set(features, 0, 0, NAN) == CML_OK);
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_NUMERIC);
    CHECK(cml_linear_regression_predict(model, features, predictions, 2) ==
          CML_ERROR_NUMERIC);
    CHECK(cml_matrix_set(features, 0, 0, DBL_MAX) == CML_OK);
    CHECK(cml_linear_regression_predict(model, features, predictions, 2) ==
          CML_ERROR_NUMERIC);
    CHECK(cml_matrix_set(features, 0, 0, rows[0]) == CML_OK);
    CHECK(cml_vector_set(targets, 0, INFINITY) == CML_OK);
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_NUMERIC);
    CHECK(cml_vector_copy_from(targets, large_targets, 2) == CML_OK);
    CHECK(cml_linear_regression_fit(model, features, targets, &options, &info) ==
          CML_ERROR_NUMERIC);
    CHECK(info.iterations == 99 && info.reason == CML_STOP_MAX_ITERATIONS);

    CHECK(cml_linear_regression_get_parameters(model, &weight, 0, &bias) ==
          CML_ERROR_DIMENSION_MISMATCH);
    CHECK(weight == 99.0 && bias == 99.0);
    CHECK(cml_linear_regression_predict(model, wrong_shape, predictions, 2) ==
          CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_linear_regression_predict(model, features, predictions, 1) ==
          CML_ERROR_DIMENSION_MISMATCH);
    CHECK(predictions[0] == 99.0 && predictions[1] == 99.0);
    CHECK(cml_linear_regression_predict(model, features, predictions, 2) == CML_OK);
    CHECK(predictions[0] == 1.0 && predictions[1] == 5.0);

    cml_linear_regression_destroy(&model);
    cml_vector_destroy(&targets);
    cml_matrix_destroy(&wrong_shape);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

int main(void)
{
    if (test_multifeature_fit() != EXIT_SUCCESS ||
        test_stop_conditions() != EXIT_SUCCESS ||
        test_errors_preserve_state() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
