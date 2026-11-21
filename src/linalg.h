#ifndef CML_LINALG_H
#define CML_LINALG_H

#include <cml/data.h>

#include "kernels/dispatch.h"

/*
 * Callers supply validated dimensions and storage. Outputs are separate
 * from inputs, and all output entries are overwritten.
 */

/* vector has one entry per column and out has one per row. */
void cml_matvec_with_bias(const cml_matrix *matrix, const double *vector,
                         double bias, double *out, const cml_kernels *kernels);

/*
 * residuals has one entry per row and feature_sums has one per column.
 * Writes X^T * residuals and returns the sum of residuals for the bias.
 */
double cml_gradient_sums(const cml_matrix *matrix, const double *residuals,
                         double *feature_sums, const cml_kernels *kernels);

/*
 * sums has one row per cluster and the same number of columns as matrix.
 * counts has one entry per cluster. labels has one valid cluster index per row.
 */
void cml_cluster_sums(const cml_matrix *matrix, const size_t *labels,
                      cml_matrix *sums, size_t *counts, const cml_kernels *kernels);

#endif
