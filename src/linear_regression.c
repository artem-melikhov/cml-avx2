#include <cml/linear_regression.h>

#include <stdlib.h>

#include "regression.h"

struct cml_linear_regression {
    cml_regression state;
};

cml_status cml_linear_regression_create(cml_linear_regression **out)
{
    if (out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    cml_linear_regression *model = malloc(sizeof(*model));
    if (model == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    *model = (cml_linear_regression){0};
    *out = model;
    return CML_OK;
}

void cml_linear_regression_destroy(cml_linear_regression **model)
{
    if (model == NULL || *model == NULL) {
        return;
    }

    cml_vector_destroy(&(*model)->state.weights);
    free(*model);
    *model = NULL;
}

cml_gradient_descent_options cml_linear_regression_default_options(void)
{
    return cml_regression_default_options();
}

cml_status cml_linear_regression_fit(cml_linear_regression *model,
                                    const cml_matrix *features,
                                    const cml_vector *targets,
                                    const cml_gradient_descent_options *options,
                                    cml_fit_info *info)
{
    if (model == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    return cml_regression_fit(&model->state, CML_REGRESSION_LINEAR, features, targets,
                              options, info);
}

cml_status cml_linear_regression_predict(const cml_linear_regression *model,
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

    status = cml_vector_copy_to(scores, out, capacity);
    cml_vector_destroy(&scores);
    return status;
}

cml_status cml_linear_regression_get_parameters(const cml_linear_regression *model,
                                               double *weights, size_t capacity,
                                               double *bias)
{
    if (model == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    return cml_regression_get_parameters(&model->state, weights, capacity, bias);
}
