#ifndef CML_KERNELS_SCALAR_H
#define CML_KERNELS_SCALAR_H

#include <stddef.h>

/*
 * Operands contain count doubles and need only ordinary double alignment.
 * The two read-only inputs may overlap. In axpy, x and y must be disjoint
 * or start at the same address.
 * For count == 0, the reductions return 0.0 and axpy does nothing. In this
 * case the operands may be NULL.
 */
double cml_dot_scalar(const double *left, const double *right, size_t count);
void cml_axpy_scalar(double *y, const double *x, double alpha, size_t count);
double cml_squared_distance_scalar(const double *left, const double *right, size_t count);

#endif
