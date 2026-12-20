#include <cml/logistic_regression.h>

#include <stdlib.h>

#include "data_internal.h"
#include "regression.h"

struct cml_logistic_regression {
    cml_regression state;
};

cml_status cml_logistic_regression_create(cml_logistic_regression **out)
{
    if (out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_logistic_regression *model = malloc(sizeof(*model));
    if (model == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    *model = (cml_logistic_regression){0};
    *out = model;
    return CML_OK;
}

void cml_logistic_regression_destroy(cml_logistic_regression **model)
{
    if (model == NULL || *model == NULL) {
        return;
    }

    cml_vector_destroy(&(*model)->state.weights);
    free(*model);
    *model = NULL;
}

cml_gradient_descent_options cml_logistic_regression_default_options(void)
{
    return cml_regression_default_options();
}

cml_status cml_logistic_regression_fit(cml_logistic_regression *model,
                                      const cml_matrix *features,
                                      const cml_vector *labels,
                                      const cml_gradient_descent_options *options,
                                      cml_fit_info *info)
{
    if (model == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    return cml_regression_fit(&model->state, CML_REGRESSION_LOGISTIC, features, labels,
                              options, info);
}

cml_lbfgs_options cml_logistic_regression_default_lbfgs_options(void)
{
    return (cml_lbfgs_options){.max_iterations = 100, .gradient_tolerance = 1e-7};
}

cml_status cml_logistic_regression_fit_lbfgs(cml_logistic_regression *model,
                                            const cml_matrix *features,
                                            const cml_vector *labels,
                                            const cml_lbfgs_options *options,
                                            cml_fit_info *info)
{
    if (model == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    return cml_regression_fit_lbfgs(&model->state, features, labels, options, info);
}

cml_status cml_logistic_regression_predict_proba(const cml_logistic_regression *model,
                                                const cml_matrix *features,
                                                double *out, size_t capacity)
{
    if (model == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_vector *scores = NULL;
    cml_status status = cml_regression_scores(&model->state, features, capacity, &scores);
    if (status != CML_OK) {
        return status;
    }
    for (size_t i = 0; i < scores->size; ++i) {
        out[i] = cml_sigmoid(scores->data[i]);
    }

    cml_vector_destroy(&scores);
    return CML_OK;
}

cml_status cml_logistic_regression_predict(const cml_logistic_regression *model,
                                          const cml_matrix *features,
                                          int *out, size_t capacity)
{
    if (model == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_vector *scores = NULL;
    cml_status status = cml_regression_scores(&model->state, features, capacity, &scores);
    if (status != CML_OK) {
        return status;
    }
    for (size_t i = 0; i < scores->size; ++i) {
        out[i] = cml_sigmoid(scores->data[i]) >= 0.5;
    }

    cml_vector_destroy(&scores);
    return CML_OK;
}

cml_status cml_logistic_regression_get_parameters(const cml_logistic_regression *model,
                                                 double *weights, size_t capacity,
                                                 double *bias)
{
    if (model == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    return cml_regression_get_parameters(&model->state, weights, capacity, bias);
}
