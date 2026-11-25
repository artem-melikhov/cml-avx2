#ifndef CML_TRAINING_H
#define CML_TRAINING_H

#include <stddef.h>

typedef struct {
    double learning_rate;
    size_t max_iterations;
    double gradient_tolerance;
} cml_gradient_descent_options;

typedef enum {
    CML_STOP_CONVERGED,
    CML_STOP_MAX_ITERATIONS
} cml_stop_reason;

typedef struct {
    size_t iterations;
    cml_stop_reason reason;
} cml_fit_info;

#endif
