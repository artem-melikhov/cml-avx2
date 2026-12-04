#include "linalg.h"

#include <string.h>

#include "data_internal.h"
#include "profile_phases.h"

void cml_matvec_with_bias(const cml_matrix *matrix, const double *vector,
                         double bias, double *out, const cml_kernels *kernels)
{
    CML_PROFILE_BEGIN();
    for (size_t i = 0; i < matrix->rows; ++i) {
        const double *row = matrix->data + i * matrix->columns;
        out[i] = kernels->dot(row, vector, matrix->columns) + bias;
    }
    CML_PROFILE_END(CML_PROFILE_MATVEC);
}

double cml_gradient_sums(const cml_matrix *matrix, const double *residuals,
                         double *feature_sums, const cml_kernels *kernels)
{
    CML_PROFILE_BEGIN();
    memset(feature_sums, 0, matrix->columns * sizeof(double));
    double bias_sum = 0.0;

    for (size_t i = 0; i < matrix->rows; ++i) {
        const double *row = matrix->data + i * matrix->columns;
        kernels->axpy(feature_sums, row, residuals[i], matrix->columns);
        bias_sum += residuals[i];
    }
    CML_PROFILE_END(CML_PROFILE_GRADIENT);
    return bias_sum;
}

void cml_cluster_sums(const cml_matrix *matrix, const size_t *labels,
                      cml_matrix *sums, size_t *counts, const cml_kernels *kernels)
{
    CML_PROFILE_BEGIN();
    memset(sums->data, 0, sums->rows * sums->columns * sizeof(double));
    memset(counts, 0, sums->rows * sizeof(size_t));

    for (size_t i = 0; i < matrix->rows; ++i) {
        size_t cluster = labels[i];
        const double *row = matrix->data + i * matrix->columns;
        double *sum = sums->data + cluster * sums->columns;
        kernels->axpy(sum, row, 1.0, matrix->columns);
        ++counts[cluster];
    }
    CML_PROFILE_END(CML_PROFILE_CLUSTER_SUMS);
}
