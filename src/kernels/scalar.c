#include "scalar.h"

double cml_dot_scalar(const double *left, const double *right, size_t count)
{
    double result = 0.0;
    for (size_t i = 0; i < count; ++i) {
        result += left[i] * right[i];
    }
    return result;
}

void cml_axpy_scalar(double *y, const double *x, double alpha, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        y[i] += alpha * x[i];
    }
}

double cml_squared_distance_scalar(const double *left, const double *right, size_t count)
{
    double result = 0.0;
    for (size_t i = 0; i < count; ++i) {
        double difference = left[i] - right[i];
        result += difference * difference;
    }
    return result;
}
