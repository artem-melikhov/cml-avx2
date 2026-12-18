#include <stdio.h>
#include <stdlib.h>

#include <cml/cml.h>

#define TRY(call) do { \
    cml_status status_ = (call); \
    if (status_ != CML_OK) { \
        fprintf(stderr, "%s failed (cml_status=%d)\n", #call, (int)status_); \
        goto cleanup; \
    } \
} while (0)

int main(void)
{
    /* Learn y = 2*x + 1, then predict two previously unseen points. */
    const double training[] = {-2, -1, 0, 1, 2};
    const double targets[] = {-3, -1, 1, 3, 5};
    const double inputs[] = {3, -3};
    const cml_gradient_descent_options options = {0.1, 500, 1e-10};
    cml_matrix *features = NULL, *new_features = NULL;
    cml_vector *values = NULL;
    cml_linear_regression *model = NULL;
    cml_fit_info info;
    double predictions[2], weight, bias;
    int result = EXIT_FAILURE;

    TRY(cml_matrix_create(5, 1, &features));
    TRY(cml_matrix_copy_from(features, training, 5));
    TRY(cml_vector_create(5, &values));
    TRY(cml_vector_copy_from(values, targets, 5));
    TRY(cml_linear_regression_create(&model));
    TRY(cml_linear_regression_fit(model, features, values, &options, &info));
    TRY(cml_linear_regression_get_parameters(model, &weight, 1, &bias));
    TRY(cml_matrix_create(2, 1, &new_features));
    TRY(cml_matrix_copy_from(new_features, inputs, 2));
    TRY(cml_linear_regression_predict(model, new_features, predictions, 2));

    printf("CML %s: linear regression\n", cml_version());
    printf("weight=%.6f, bias=%.6f; updates=%zu, stop=%s\n", weight, bias,
           info.iterations, info.reason == CML_STOP_CONVERGED ? "converged" : "limit");
    for (size_t i = 0; i < 2; ++i) {
        printf("x=%.2f -> y=%.6f\n", inputs[i], predictions[i]);
    }
    result = EXIT_SUCCESS;

cleanup:
    cml_matrix_destroy(&new_features);
    cml_linear_regression_destroy(&model);
    cml_vector_destroy(&values);
    cml_matrix_destroy(&features);
    return result;
}
