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
    /* Row-major 4-by-2 training matrix: two well separated groups. */
    const double training[] = {-3, -2, -1, -2, 1, 2, 3, 2};
    const double inputs[] = {-2, -1.5, 2, 1.5, 0, 0};
    const cml_kmeans_options options = {2, 100, 1e-8, 1729};
    cml_matrix *features = NULL, *new_features = NULL, *centers = NULL;
    cml_kmeans *model = NULL;
    cml_fit_info info;
    double coordinates[4], inertia;
    size_t groups[3];
    int result = EXIT_FAILURE;

    TRY(cml_matrix_create(4, 2, &features));
    TRY(cml_matrix_copy_from(features, training, 8));
    TRY(cml_kmeans_create(&model));
    TRY(cml_kmeans_fit(model, features, &options, &info));
    /* This is an owning copy; it must be destroyed separately. */
    TRY(cml_kmeans_get_centers(model, &centers));
    TRY(cml_matrix_copy_to(centers, coordinates, 4));
    TRY(cml_kmeans_get_inertia(model, &inertia));
    TRY(cml_matrix_create(3, 2, &new_features));
    TRY(cml_matrix_copy_from(new_features, inputs, 6));
    TRY(cml_kmeans_predict(model, new_features, groups, 3));

    printf("CML %s: k-means\n", cml_version());
    printf("updates=%zu, stop=%s; inertia=%.6f\n", info.iterations,
           info.reason == CML_STOP_CONVERGED ? "converged" : "limit", inertia);
    for (size_t i = 0; i < 2; ++i) {
        printf("center %zu=(%.6f, %.6f)\n", i, coordinates[2 * i], coordinates[2 * i + 1]);
    }
    for (size_t i = 0; i < 3; ++i) {
        printf("point=(%.2f, %.2f) -> cluster=%zu\n", inputs[2 * i], inputs[2 * i + 1], groups[i]);
    }
    result = EXIT_SUCCESS;

cleanup:
    cml_matrix_destroy(&new_features);
    cml_matrix_destroy(&centers);
    cml_kmeans_destroy(&model);
    cml_matrix_destroy(&features);
    return result;
}
