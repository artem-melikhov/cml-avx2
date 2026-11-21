#include "linalg.h"

#include <string.h>

#include "data_internal.h"

void cml_matvec_with_bias(const cml_matrix *matrix, const double *vector,
                         double bias, double *out, const cml_kernels *kernels)
{
    for (size_t i = 0; i < matrix->rows; ++i) {
        const double *row = matrix->data + i * matrix->columns;
        out[i] = kernels->dot(row, vector, matrix->columns) + bias;
    }
}

double cml_gradient_sums(const cml_matrix *matrix, const double *residuals,
                         double *feature_sums, const cml_kernels *kernels)
{
    memset(feature_sums, 0, matrix->columns * sizeof(double));
    double bias_sum = 0.0;

    for (size_t i = 0; i < matrix->rows; ++i) {
        const double *row = matrix->data + i * matrix->columns;
        kernels->axpy(feature_sums, row, residuals[i], matrix->columns);
        bias_sum += residuals[i];
    }
    return bias_sum;
}

void cml_cluster_sums(const cml_matrix *matrix, const size_t *labels,
                      cml_matrix *sums, size_t *counts, const cml_kernels *kernels)
{
    memset(sums->data, 0, sums->rows * sums->columns * sizeof(double));
    memset(counts, 0, sums->rows * sizeof(size_t));

    for (size_t i = 0; i < matrix->rows; ++i) {
        size_t cluster = labels[i];
        const double *row = matrix->data + i * matrix->columns;
        double *sum = sums->data + cluster * sums->columns;
        kernels->axpy(sum, row, 1.0, matrix->columns);
        ++counts[cluster];
    }
}
