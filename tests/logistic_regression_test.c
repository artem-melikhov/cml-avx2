#include <float.h>
#include <math.h>

#include <cml/cml.h>

#include "check.h"

static int test_classification_and_sigmoid(void)
{
    const double rows[] = {-2.0, -1.0, -2.0, 1.0, 2.0, -1.0, 2.0, 1.0};
    const double targets[] = {0.0, 0.0, 1.0, 1.0};
    const double new_rows[] = {
        -2.0, 5.0, 2.0, -5.0, 0.0, 0.0, -1000.0, 0.0, 1000.0, 0.0
    };
    cml_matrix *features = NULL;
    cml_matrix *new_features = NULL;
    cml_vector *labels = NULL;
    cml_logistic_regression *model = NULL;
    cml_fit_info info;
    double probabilities[] = {-1.0, -1.0, -1.0, -1.0, -1.0, 99.0};
    int classes[] = {-1, -1, -1, -1, -1, 99};

    CHECK(cml_matrix_create(4, 2, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 8) == CML_OK);
    CHECK(cml_vector_create(4, &labels) == CML_OK);
    CHECK(cml_vector_copy_from(labels, targets, 4) == CML_OK);
    CHECK(cml_logistic_regression_create(&model) == CML_OK);

    const cml_gradient_descent_options options = {
        .learning_rate = 0.5,
        .max_iterations = 200,
        .gradient_tolerance = 0.02
    };
    CHECK(cml_logistic_regression_fit(model, features, labels, &options, &info) == CML_OK);
    CHECK(info.reason == CML_STOP_CONVERGED);
    CHECK(info.iterations > 0 && info.iterations < options.max_iterations);
    cml_matrix_destroy(&features);
    cml_vector_destroy(&labels);

    CHECK(cml_matrix_create(5, 2, &new_features) == CML_OK);
    CHECK(cml_matrix_copy_from(new_features, new_rows, 10) == CML_OK);
    CHECK(cml_logistic_regression_predict_proba(model, new_features, probabilities, 6) == CML_OK);
    CHECK(cml_logistic_regression_predict(model, new_features, classes, 6) == CML_OK);
    for (size_t i = 0; i < 5; ++i) {
        CHECK(isfinite(probabilities[i]) && probabilities[i] >= 0.0 && probabilities[i] <= 1.0);
        CHECK(classes[i] == (probabilities[i] >= 0.5));
    }
    CHECK(probabilities[0] < 0.02 && classes[0] == 0);
    CHECK(probabilities[1] > 0.98 && classes[1] == 1);
    CHECK(probabilities[2] == 0.5 && classes[2] == 1);
    CHECK(probabilities[3] == 0.0 && classes[3] == 0);
    CHECK(probabilities[4] == 1.0 && classes[4] == 1);
    CHECK(probabilities[5] == 99.0 && classes[5] == 99);

    cml_matrix_destroy(&new_features);
    cml_logistic_regression_destroy(&model);
    CHECK(model == NULL);
    cml_logistic_regression_destroy(&model);
    cml_logistic_regression_destroy(NULL);
    return EXIT_SUCCESS;
}

static int test_update_and_invalid_inputs(void)
{
    const double rows[] = {-2.0, 0.0, 2.0};
    const double targets[] = {0.0, 1.0, 1.0};
    const double invalid_labels[] = {-1.0, 0.5, 2.0};
    cml_matrix *features = NULL;
    cml_matrix *wrong_shape = NULL;
    cml_vector *labels = NULL;
    cml_logistic_regression *model = NULL;
    cml_fit_info info;
    double weight = 99.0;
    double bias = 99.0;
    double probabilities[] = {-1.0, -1.0, -1.0};
    int classes[] = {-1, -1, -1};

    CHECK(cml_matrix_create(3, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 3) == CML_OK);
    CHECK(cml_matrix_create(1, 2, &wrong_shape) == CML_OK);
    CHECK(cml_vector_create(3, &labels) == CML_OK);
    CHECK(cml_vector_copy_from(labels, targets, 3) == CML_OK);
    CHECK(cml_logistic_regression_create(&model) == CML_OK);
    CHECK(cml_logistic_regression_predict(model, features, classes, 3) == CML_ERROR_NOT_FITTED);
    CHECK(cml_logistic_regression_predict_proba(model, features, probabilities, 3) ==
          CML_ERROR_NOT_FITTED);

    cml_gradient_descent_options options = cml_logistic_regression_default_options();
    options.learning_rate = 0.75;
    options.max_iterations = 1;
    options.gradient_tolerance = 0.0;
    CHECK(cml_logistic_regression_fit(model, features, labels, &options, &info) == CML_OK);
    CHECK(info.iterations == 1 && info.reason == CML_STOP_MAX_ITERATIONS);
    CHECK(cml_logistic_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(fabs(weight - 0.5) < 1e-12 && fabs(bias - 0.125) < 1e-12);

    info = (cml_fit_info){.iterations = 99, .reason = CML_STOP_CONVERGED};
    CHECK(cml_logistic_regression_fit(model, wrong_shape, labels, &options, &info) ==
          CML_ERROR_DIMENSION_MISMATCH);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(cml_vector_set(labels, 0, invalid_labels[i]) == CML_OK);
        CHECK(cml_logistic_regression_fit(model, features, labels, &options, &info) ==
              CML_ERROR_INVALID_ARGUMENT);
    }
    CHECK(cml_vector_set(labels, 0, NAN) == CML_OK);
    CHECK(cml_logistic_regression_fit(model, features, labels, &options, &info) ==
          CML_ERROR_NUMERIC);

    CHECK(cml_vector_copy_from(labels, targets, 3) == CML_OK);
    CHECK(cml_matrix_set(features, 0, 0, -DBL_MAX) == CML_OK);
    CHECK(cml_matrix_set(features, 2, 0, DBL_MAX) == CML_OK);
    CHECK(cml_logistic_regression_fit(model, features, labels, &options, &info) ==
          CML_ERROR_NUMERIC);
    CHECK(cml_matrix_set(features, 0, 0, rows[0]) == CML_OK);
    CHECK(cml_matrix_set(features, 2, 0, rows[2]) == CML_OK);
    CHECK(info.iterations == 99 && info.reason == CML_STOP_CONVERGED);

    CHECK(cml_logistic_regression_predict_proba(model, features, probabilities, 2) ==
          CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_logistic_regression_predict(model, wrong_shape, classes, 3) ==
          CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_matrix_set(features, 1, 0, INFINITY) == CML_OK);
    CHECK(cml_logistic_regression_predict(model, features, classes, 3) == CML_ERROR_NUMERIC);
    CHECK(cml_logistic_regression_predict_proba(model, features, probabilities, 3) ==
          CML_ERROR_NUMERIC);
    CHECK(probabilities[0] == -1.0 && probabilities[1] == -1.0 && probabilities[2] == -1.0);
    CHECK(classes[0] == -1 && classes[1] == -1 && classes[2] == -1);
    CHECK(cml_matrix_set(features, 1, 0, rows[1]) == CML_OK);
    CHECK(cml_logistic_regression_predict(model, features, classes, 3) == CML_OK);
    CHECK(classes[0] == 0 && classes[1] == 1 && classes[2] == 1);

    cml_logistic_regression_destroy(&model);
    cml_vector_destroy(&labels);
    cml_matrix_destroy(&wrong_shape);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

static int test_lbfgs(void)
{
    const double rows[] = {-1, -1, -1, -1, 1, 1, 1, 1};
    const double targets[] = {0, 0, 0, 1, 0, 1, 1, 1};
    cml_matrix *features = NULL;
    cml_vector *labels = NULL;
    cml_logistic_regression *model = NULL;
    CHECK(cml_matrix_create(8, 1, &features) == CML_OK);
    CHECK(cml_matrix_copy_from(features, rows, 8) == CML_OK);
    CHECK(cml_vector_create(8, &labels) == CML_OK);
    CHECK(cml_vector_copy_from(labels, targets, 8) == CML_OK);
    CHECK(cml_logistic_regression_create(&model) == CML_OK);

    cml_fit_info info;
    cml_lbfgs_options options = cml_logistic_regression_default_lbfgs_options();
    options.max_iterations = 1;
    options.gradient_tolerance = 0;
    CHECK(cml_logistic_regression_fit_lbfgs(model, features, labels, &options, &info) == CML_OK);
    CHECK(info.reason == CML_STOP_MAX_ITERATIONS && info.iterations == 1);
    CHECK(cml_logistic_regression_fit_lbfgs(model, features, labels, NULL, &info) == CML_OK);
    CHECK(info.reason == CML_STOP_CONVERGED && info.iterations > 1);

    double weight, bias;
    CHECK(cml_logistic_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(fabs(weight - log(3.0)) < 1e-6 && fabs(bias) < 1e-8);
    CHECK(cml_vector_set(labels, 0, 0.5) == CML_OK);
    info.iterations = 99;
    CHECK(cml_logistic_regression_fit_lbfgs(model, features, labels, NULL, &info)
          == CML_ERROR_INVALID_ARGUMENT);
    CHECK(info.iterations == 99);
    CHECK(cml_logistic_regression_get_parameters(model, &weight, 1, &bias) == CML_OK);
    CHECK(fabs(weight - log(3.0)) < 1e-6 && fabs(bias) < 1e-8);
    cml_logistic_regression_destroy(&model);
    cml_vector_destroy(&labels);
    cml_matrix_destroy(&features);
    return EXIT_SUCCESS;
}

int main(void)
{
    if (test_classification_and_sigmoid() != EXIT_SUCCESS ||
        test_update_and_invalid_inputs() != EXIT_SUCCESS ||
        test_lbfgs() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
