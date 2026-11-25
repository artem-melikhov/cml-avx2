#include "regression.h"

#include <math.h>
#include <stdbool.h>

#include "data_internal.h"
#include "linalg.h"

static bool all_finite(const double *values, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(values[i])) {
            return false;
        }
    }
    return true;
}

double cml_sigmoid(double value)
{
    if (value >= 0.0) {
        return 1.0 / (1.0 + exp(-value));
    }

    double exponential = exp(value);
    return exponential / (1.0 + exponential);
}

static cml_status compute_residuals(cml_vector *scores, const cml_vector *targets,
                                    cml_regression_kind kind)
{
    if (kind == CML_REGRESSION_LOGISTIC) {
        for (size_t i = 0; i < scores->size; ++i) {
            double score = scores->data[i];
            if (!isfinite(score)) {
                return CML_ERROR_NUMERIC;
            }
            /* For label 1, use sigmoid(z) - 1 == -sigmoid(-z). */
            scores->data[i] = targets->data[i] == 1.0
                ? -cml_sigmoid(-score)
                : cml_sigmoid(score);
        }
        return CML_OK;
    }

    for (size_t i = 0; i < scores->size; ++i) {
        scores->data[i] -= targets->data[i];
    }
    return all_finite(scores->data, scores->size) ? CML_OK : CML_ERROR_NUMERIC;
}

static cml_status compute_gradient(const cml_kernels *kernels,
                                   const cml_matrix *features, const cml_vector *targets,
                                   const cml_vector *weights, double bias,
                                   cml_regression_kind kind,
                                   cml_vector *residuals, cml_vector *gradient,
                                   double *bias_gradient)
{
    cml_matvec_with_bias(features, weights->data, bias, residuals->data, kernels);
    cml_status status = compute_residuals(residuals, targets, kind);
    if (status != CML_OK) {
        return status;
    }

    double bias_sum = cml_gradient_sums(features, residuals->data, gradient->data, kernels);
    double count = (double)features->rows;
    *bias_gradient = bias_sum / count;
    for (size_t i = 0; i < gradient->size; ++i) {
        gradient->data[i] /= count;
    }
    return CML_OK;
}

static double gradient_norm(const cml_vector *gradient, double bias_gradient)
{
    double norm = fabs(bias_gradient);
    for (size_t i = 0; i < gradient->size; ++i) {
        norm = hypot(norm, gradient->data[i]);
    }
    return norm;
}

cml_gradient_descent_options cml_regression_default_options(void)
{
    return (cml_gradient_descent_options){
        .learning_rate = 0.01,
        .max_iterations = 1000,
        .gradient_tolerance = 1e-8
    };
}

cml_status cml_regression_fit(cml_regression *model, cml_regression_kind kind,
                              const cml_matrix *features, const cml_vector *targets,
                              const cml_gradient_descent_options *options,
                              cml_fit_info *info)
{
    if (features == NULL || targets == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (features->rows != targets->size) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    cml_gradient_descent_options settings = options == NULL
        ? cml_regression_default_options()
        : *options;
    if (!isfinite(settings.learning_rate) || settings.learning_rate <= 0.0 ||
        settings.max_iterations == 0 || !isfinite(settings.gradient_tolerance) ||
        settings.gradient_tolerance < 0.0) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (!all_finite(features->data, features->rows * features->columns) ||
        !all_finite(targets->data, targets->size)) {
        return CML_ERROR_NUMERIC;
    }
    if (kind == CML_REGRESSION_LOGISTIC) {
        for (size_t i = 0; i < targets->size; ++i) {
            if (targets->data[i] != 0.0 && targets->data[i] != 1.0) {
                return CML_ERROR_INVALID_ARGUMENT;
            }
        }
    }

    cml_vector *weights = NULL;
    cml_vector *residuals = NULL;
    cml_vector *gradient = NULL;
    double bias = 0.0;
    cml_fit_info result = {0};

    cml_status status = cml_vector_create(features->columns, &weights);
    if (status != CML_OK) {
        goto cleanup;
    }
    status = cml_vector_create(features->rows, &residuals);
    if (status != CML_OK) {
        goto cleanup;
    }
    status = cml_vector_create(features->columns, &gradient);
    if (status != CML_OK) {
        goto cleanup;
    }

    const cml_kernels *kernels = cml_get_kernels();
    for (;;) {
        double bias_gradient;
        status = compute_gradient(kernels, features, targets, weights, bias, kind, residuals,
                                  gradient, &bias_gradient);
        if (status != CML_OK) {
            goto cleanup;
        }

        double norm = gradient_norm(gradient, bias_gradient);
        if (!isfinite(norm)) {
            status = CML_ERROR_NUMERIC;
            goto cleanup;
        }
        if (norm <= settings.gradient_tolerance) {
            result.reason = CML_STOP_CONVERGED;
            break;
        }
        if (result.iterations == settings.max_iterations) {
            result.reason = CML_STOP_MAX_ITERATIONS;
            break;
        }

        kernels->axpy(weights->data, gradient->data, -settings.learning_rate, weights->size);
        bias -= settings.learning_rate * bias_gradient;
        if (!isfinite(bias) || !all_finite(weights->data, weights->size)) {
            status = CML_ERROR_NUMERIC;
            goto cleanup;
        }
        ++result.iterations;
    }

    cml_vector_destroy(&model->weights);
    model->weights = weights;
    model->bias = bias;
    weights = NULL;
    if (info != NULL) {
        *info = result;
    }

cleanup:
    cml_vector_destroy(&gradient);
    cml_vector_destroy(&residuals);
    cml_vector_destroy(&weights);
    return status;
}

cml_status cml_regression_scores(const cml_regression *model, const cml_matrix *features,
                                 size_t capacity, cml_vector **out)
{
    if (features == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (model->weights == NULL) {
        return CML_ERROR_NOT_FITTED;
    }
    if (features->columns != model->weights->size || capacity < features->rows) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    cml_vector *predictions = NULL;
    cml_status status = cml_vector_create(features->rows, &predictions);
    if (status != CML_OK) {
        return status;
    }

    cml_matvec_with_bias(features, model->weights->data, model->bias, predictions->data,
                         cml_get_kernels());
    if (!all_finite(predictions->data, predictions->size)) {
        cml_vector_destroy(&predictions);
        return CML_ERROR_NUMERIC;
    }

    *out = predictions;
    return CML_OK;
}

cml_status cml_regression_get_parameters(const cml_regression *model, double *weights,
                                         size_t capacity, double *bias)
{
    if (weights == NULL || bias == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (model->weights == NULL) {
        return CML_ERROR_NOT_FITTED;
    }

    cml_status status = cml_vector_copy_to(model->weights, weights, capacity);
    if (status == CML_OK) {
        *bias = model->bias;
    }
    return status;
}
