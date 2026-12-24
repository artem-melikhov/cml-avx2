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
    const double training[] = {-2, -1, 1, 2};
    const double targets[] = {0, 0, 1, 1};
    const double inputs[] = {-1.5, 0, 1.5};
    cml_matrix *features = NULL, *new_features = NULL;
    cml_vector *labels = NULL;
    cml_logistic_regression *model = NULL;
    cml_fit_info info;
    double probabilities[3];
    int classes[3];
    int result = EXIT_FAILURE;

    TRY(cml_matrix_create(4, 1, &features));
    TRY(cml_matrix_copy_from(features, training, 4));
    TRY(cml_vector_create(4, &labels));
    TRY(cml_vector_copy_from(labels, targets, 4));
    TRY(cml_logistic_regression_create(&model));
#ifdef CML_USE_LBFGS
    TRY(cml_logistic_regression_fit_lbfgs(model, features, labels, NULL, &info));
#else
    const cml_gradient_descent_options options = {0.5, 2000, 1e-6};
    TRY(cml_logistic_regression_fit(model, features, labels, &options, &info));
#endif
    TRY(cml_matrix_create(3, 1, &new_features));
    TRY(cml_matrix_copy_from(new_features, inputs, 3));
    TRY(cml_logistic_regression_predict_proba(model, new_features, probabilities, 3));
    TRY(cml_logistic_regression_predict(model, new_features, classes, 3));

    printf("CML %s: logistic regression\n", cml_version());
    printf("updates=%zu, stop=%s\n", info.iterations,
           info.reason == CML_STOP_CONVERGED ? "converged" : "limit");
    for (size_t i = 0; i < 3; ++i) {
        printf("x=%.2f -> p(class 1)=%.6f, class=%d\n",
               inputs[i], probabilities[i], classes[i]);
    }
    result = EXIT_SUCCESS;

cleanup:
    cml_matrix_destroy(&new_features);
    cml_logistic_regression_destroy(&model);
    cml_vector_destroy(&labels);
    cml_matrix_destroy(&features);
    return result;
}
