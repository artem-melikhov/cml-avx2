#include "regression.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
                                    cml_regression_kind kind, double *loss)
{
    if (kind == CML_REGRESSION_LOGISTIC) {
        double sum = 0.0;
        for (size_t i = 0; i < scores->size; ++i) {
            double score = scores->data[i];
            if (!isfinite(score)) {
                return CML_ERROR_NUMERIC;
            }
            const bool positive = targets->data[i] == 1.0;
            if (loss == NULL) {
                scores->data[i] = positive ? -cml_sigmoid(-score) : cml_sigmoid(score);
                continue;
            }
            const double margin = positive ? score : -score;
            const double exp_margin = exp(-fabs(margin));
            const double error = margin >= 0.0
                ? exp_margin / (1.0 + exp_margin) : 1.0 / (1.0 + exp_margin);
            scores->data[i] = positive ? -error : error;
            sum += log1p(exp_margin) + fmax(-margin, 0.0);
        }
        if (loss != NULL) {
            *loss = sum / (double)scores->size;
            if (!isfinite(*loss)) {
                return CML_ERROR_NUMERIC;
            }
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
                                   const double *weights, double bias,
                                   cml_regression_kind kind,
                                   cml_vector *residuals, double *gradient,
                                   double *bias_gradient, double *loss)
{
    cml_matvec_with_bias(features, weights, bias, residuals->data, kernels);
    cml_status status = compute_residuals(residuals, targets, kind, loss);
    if (status != CML_OK) {
        return status;
    }

    double bias_sum = cml_gradient_sums(features, residuals->data, gradient, kernels);
    double count = (double)features->rows;
    *bias_gradient = bias_sum / count;
    for (size_t i = 0; i < features->columns; ++i) {
        gradient[i] /= count;
    }
    return CML_OK;
}

static double gradient_norm(const double *gradient, size_t count, double bias_gradient)
{
    double norm = fabs(bias_gradient);
    for (size_t i = 0; i < count; ++i) {
        norm = hypot(norm, gradient[i]);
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

static cml_status validate_training_data(const cml_matrix *features, const cml_vector *targets,
                                         cml_regression_kind kind)
{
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
    return CML_OK;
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
    cml_status status = validate_training_data(features, targets, kind);
    if (status != CML_OK) {
        return status;
    }

    cml_vector *weights = NULL;
    cml_vector *residuals = NULL;
    cml_vector *gradient = NULL;
    double bias = 0.0;
    cml_fit_info result = {0};

    status = cml_vector_create(features->columns, &weights);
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
        status = compute_gradient(kernels, features, targets, weights->data, bias, kind,
                                  residuals, gradient->data, &bias_gradient, NULL);
        if (status != CML_OK) {
            goto cleanup;
        }

        double norm = gradient_norm(gradient->data, gradient->size, bias_gradient);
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

enum { LBFGS_HISTORY = 8, LBFGS_LINE_SEARCH_STEPS = 32 };

typedef struct {
    size_t count;
    size_t next;
    double *steps;
    double *gradient_deltas;
    double rho[LBFGS_HISTORY];
    double inverse_scale[LBFGS_HISTORY];
} lbfgs_history;

static void lbfgs_direction(const cml_kernels *kernels, const lbfgs_history *history,
                           const double *gradient, double *direction, size_t count)
{
    double alpha[LBFGS_HISTORY];
    memcpy(direction, gradient, count * sizeof(*direction));
    /* The two-loop recursion applies the inverse Hessian approximation. */
    for (size_t i = 0; i < history->count; ++i) {
        size_t slot = (history->next + LBFGS_HISTORY - i - 1) % LBFGS_HISTORY;
        const double *s = history->steps + slot * count;
        const double *y = history->gradient_deltas + slot * count;
        alpha[slot] = history->rho[slot] * kernels->dot(s, direction, count);
        kernels->axpy(direction, y, -alpha[slot], count);
    }
    double scale = 1.0;
    if (history->count > 0) {
        size_t newest = (history->next + LBFGS_HISTORY - 1) % LBFGS_HISTORY;
        scale = history->inverse_scale[newest];
    }
    for (size_t i = 0; i < count; ++i) {
        direction[i] *= scale;
    }
    for (size_t i = history->count; i > 0; --i) {
        size_t slot = (history->next + LBFGS_HISTORY - i) % LBFGS_HISTORY;
        const double *s = history->steps + slot * count;
        const double *y = history->gradient_deltas + slot * count;
        double beta = history->rho[slot] * kernels->dot(y, direction, count);
        kernels->axpy(direction, s, alpha[slot] - beta, count);
    }
    for (size_t i = 0; i < count; ++i) {
        direction[i] = -direction[i];
    }
}

static void lbfgs_remember(const cml_kernels *kernels, lbfgs_history *history,
                           const double *x, const double *trial, const double *gradient,
                           const double *trial_gradient, size_t count)
{
    size_t slot = history->next;
    double *s = history->steps + slot * count;
    double *y = history->gradient_deltas + slot * count;
    for (size_t i = 0; i < count; ++i) {
        s[i] = trial[i] - x[i];
        y[i] = trial_gradient[i] - gradient[i];
    }
    double curvature = kernels->dot(s, y, count);
    double squared_norm = kernels->dot(y, y, count);
    double rho = 1.0 / curvature;
    double scale = curvature / squared_norm;
    if (curvature <= 0.0 || !isfinite(rho) || !isfinite(scale) || scale <= 0.0) {
        /* This slot may already have held an older correction. */
        history->count = 0;
        return;
    }
    history->rho[slot] = rho;
    history->inverse_scale[slot] = scale;
    history->next = (slot + 1) % LBFGS_HISTORY;
    if (history->count < LBFGS_HISTORY) {
        ++history->count;
    }
}

cml_status cml_regression_fit_lbfgs(cml_regression *model, const cml_matrix *features,
                                    const cml_vector *targets,
                                    const cml_lbfgs_options *options, cml_fit_info *info)
{
    if (features == NULL || targets == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (features->rows != targets->size) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }
    cml_lbfgs_options settings = options == NULL
        ? cml_logistic_regression_default_lbfgs_options() : *options;
    if (settings.max_iterations == 0 || !isfinite(settings.gradient_tolerance) ||
        settings.gradient_tolerance < 0.0) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    cml_status status = validate_training_data(features, targets, CML_REGRESSION_LOGISTIC);
    if (status != CML_OK) {
        return status;
    }

    size_t columns = features->columns;
    size_t count = columns + 1; /* Last element is the intercept. */
    const size_t vectors = 5 + 2 * LBFGS_HISTORY;
    if (count > SIZE_MAX / sizeof(double) / vectors) {
        return CML_ERROR_OVERFLOW;
    }
    double *memory = calloc(vectors * count, sizeof(*memory));
    if (memory == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }
    double *x = memory;
    double *gradient = x + count;
    double *trial = gradient + count;
    double *trial_gradient = trial + count;
    double *direction = trial_gradient + count;
    lbfgs_history history = {.steps = direction + count,
                             .gradient_deltas = direction + (1 + LBFGS_HISTORY) * count};

    cml_vector *residuals = NULL;
    status = cml_vector_create(features->rows, &residuals);
    if (status != CML_OK) {
        goto cleanup_lbfgs;
    }
    const cml_kernels *kernels = cml_get_kernels();
    cml_fit_info result = {0};
    double loss;
    status = compute_gradient(kernels, features, targets, x, x[columns],
                              CML_REGRESSION_LOGISTIC, residuals, gradient,
                              &gradient[columns], &loss);
    if (status != CML_OK || !all_finite(gradient, count)) {
        status = CML_ERROR_NUMERIC;
        goto cleanup_lbfgs;
    }

    for (;;) {
        if (gradient_norm(gradient, columns, gradient[columns]) <= settings.gradient_tolerance) {
            result.reason = CML_STOP_CONVERGED;
            break;
        }
        if (result.iterations == settings.max_iterations) {
            result.reason = CML_STOP_MAX_ITERATIONS;
            break;
        }
        lbfgs_direction(kernels, &history, gradient, direction, count);
        double slope = kernels->dot(gradient, direction, count);
        if (!isfinite(slope) || slope >= 0.0) {
            history.count = 0;
            lbfgs_direction(kernels, &history, gradient, direction, count);
            slope = kernels->dot(gradient, direction, count);
            if (!isfinite(slope) || slope >= 0.0) {
                status = CML_ERROR_NUMERIC;
                goto cleanup_lbfgs;
            }
        }

        double step = 1.0;
        double trial_loss;
        bool accepted = false;
        for (size_t attempt = 0; attempt < LBFGS_LINE_SEARCH_STEPS; ++attempt, step *= 0.5) {
            memcpy(trial, x, count * sizeof(*trial));
            kernels->axpy(trial, direction, step, count);
            if (!all_finite(trial, count)) {
                continue;
            }
            status = compute_gradient(kernels, features, targets, trial, trial[columns],
                                      CML_REGRESSION_LOGISTIC, residuals, trial_gradient,
                                      &trial_gradient[columns], &trial_loss);
            if (status == CML_OK && all_finite(trial_gradient, count) &&
                trial_loss <= loss + 1e-4 * step * slope) {
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            status = CML_ERROR_NUMERIC;
            goto cleanup_lbfgs;
        }
        lbfgs_remember(kernels, &history, x, trial, gradient, trial_gradient, count);
        memcpy(x, trial, count * sizeof(*x));
        memcpy(gradient, trial_gradient, count * sizeof(*gradient));
        loss = trial_loss;
        ++result.iterations;
    }

    cml_vector *weights = NULL;
    status = cml_vector_create(columns, &weights);
    if (status == CML_OK) {
        memcpy(weights->data, x, columns * sizeof(*x));
        cml_vector_destroy(&model->weights);
        model->weights = weights;
        model->bias = x[columns];
        if (info != NULL) {
            *info = result;
        }
    }

cleanup_lbfgs:
    cml_vector_destroy(&residuals);
    free(memory);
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
