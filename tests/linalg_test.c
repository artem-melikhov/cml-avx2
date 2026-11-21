#include <stdalign.h>
#include <stdlib.h>

#include "check.h"
#include "kernels/scalar.h"
#include "linalg.h"

static int test_scalar_kernels(void)
{
    alignas(32) const double left_storage[] = {99.0, -2.0, 0.0, 3.0, -1.0, 4.0,
                                               2.0, -3.0, 0.0, 1.0};
    alignas(32) const double right_storage[] = {99.0, 3.0, -4.0, -1.0, 2.0, 0.0,
                                                -2.0, 3.0, 5.0, -1.0};
    const double *left = left_storage + 1;
    const double *right = right_storage + 1;
    const double dot[] = {0.0, -6.0, -6.0, -9.0, -11.0, -11.0, -15.0, -24.0, -24.0, -25.0};
    const double distance[] = {0.0, 25.0, 41.0, 57.0, 66.0, 82.0, 98.0, 134.0, 159.0, 163.0};
    const double updated[] = {-3.5, 2.0, 3.5, -2.0, 4.0, 3.0, -4.5, -2.5, 1.5};
    const size_t length = sizeof(updated) / sizeof(updated[0]);

    CHECK(cml_dot_scalar(NULL, NULL, 0) == 0.0);
    CHECK(cml_squared_distance_scalar(NULL, NULL, 0) == 0.0);
    cml_axpy_scalar(NULL, NULL, 1.0, 0);

    for (size_t count = 0; count <= length; ++count) {
        CHECK(cml_dot_scalar(left, right, count) == dot[count]);
        CHECK(cml_squared_distance_scalar(left, right, count) == distance[count]);
        CHECK(cml_squared_distance_scalar(right, left, count) == distance[count]);

        alignas(32) double y_storage[11];
        double *y = y_storage + 1;
        y_storage[0] = 99.0;
        y[length] = 99.0;
        for (size_t i = 0; i < length; ++i) {
            y[i] = left[i];
        }

        cml_axpy_scalar(y, right, -0.5, count);
        CHECK(y_storage[0] == 99.0 && y[length] == 99.0);
        for (size_t i = 0; i < length; ++i) {
            CHECK(y[i] == (i < count ? updated[i] : left[i]));
        }
    }

    double shared[] = {-1.0, 3.0, 4.0};
    CHECK(cml_dot_scalar(shared, shared, 3) == 26.0);
    CHECK(cml_squared_distance_scalar(shared, shared, 3) == 0.0);
    cml_axpy_scalar(shared, shared, 2.0, 3);
    CHECK(shared[0] == -3.0 && shared[1] == 9.0 && shared[2] == 12.0);
    return EXIT_SUCCESS;
}

static int test_matrix_operations(void)
{
    const cml_kernels *kernels = cml_get_kernels();
    cml_matrix *matrix = NULL;
    cml_matrix *sums = NULL;
    const double rows[] = {1.0, -2.0, 3.0, 4.0, -1.0, 2.0};
    const double weights[] = {2.0, -1.0};
    const double residuals[] = {2.0, -1.0, 3.0};
    const size_t labels[] = {0, 1, 1};
    double prediction[3];
    double gradients[] = {99.0, 99.0};
    double cluster_values[] = {99.0, 99.0, 99.0, 99.0, 99.0, 99.0};
    size_t counts[] = {99, 99, 99};

    CHECK(cml_matrix_create(3, 2, &matrix) == CML_OK);
    CHECK(cml_matrix_copy_from(matrix, rows, 6) == CML_OK);

    cml_matvec_with_bias(matrix, weights, 0.0, prediction, kernels);
    CHECK(prediction[0] == 4.0 && prediction[1] == 2.0 && prediction[2] == -4.0);
    cml_matvec_with_bias(matrix, weights, -1.5, prediction, kernels);
    CHECK(prediction[0] == 2.5 && prediction[1] == 0.5 && prediction[2] == -5.5);

    CHECK(cml_gradient_sums(matrix, residuals, gradients, kernels) == 4.0);
    CHECK(gradients[0] == -4.0 && gradients[1] == -2.0);

    CHECK(cml_matrix_create(3, 2, &sums) == CML_OK);
    CHECK(cml_matrix_copy_from(sums, cluster_values, 6) == CML_OK);
    cml_cluster_sums(matrix, labels, sums, counts, kernels);
    CHECK(cml_matrix_copy_to(sums, cluster_values, 6) == CML_OK);
    CHECK(cluster_values[0] == 1.0 && cluster_values[1] == -2.0 && counts[0] == 1);
    CHECK(cluster_values[2] == 2.0 && cluster_values[3] == 6.0 && counts[1] == 2);
    CHECK(cluster_values[4] == 0.0 && cluster_values[5] == 0.0 && counts[2] == 0);

    cml_matrix_destroy(&sums);
    cml_matrix_destroy(&matrix);
    return EXIT_SUCCESS;
}

int main(void)
{
    if (test_scalar_kernels() != EXIT_SUCCESS || test_matrix_operations() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
