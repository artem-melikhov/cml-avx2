#ifndef CML_LOGISTIC_REGRESSION_H
#define CML_LOGISTIC_REGRESSION_H

#include <cml/data.h>
#include <cml/training.h>

typedef struct cml_logistic_regression cml_logistic_regression;

/* Creation assigns *out on success only. Destruction clears the owning pointer. */
cml_status cml_logistic_regression_create(cml_logistic_regression **out);
void cml_logistic_regression_destroy(cml_logistic_regression **model);

cml_gradient_descent_options cml_logistic_regression_default_options(void);

/*
 * Fit starts at zero and reads one label (0.0 or 1.0) per feature row.
 * NULL options select the defaults. The rate is positive and finite,
 * max_iterations is positive, and gradient_tolerance is finite and nonnegative.
 * Optional info reports the number of parameter updates and why fit stopped.
 * Reaching the limit with finite results is successful. On failure the prior
 * model and info are preserved.
 */
cml_status cml_logistic_regression_fit(cml_logistic_regression *model,
                                      const cml_matrix *features,
                                      const cml_vector *labels,
                                      const cml_gradient_descent_options *options,
                                      cml_fit_info *info);

typedef struct {
    size_t max_iterations;
    double gradient_tolerance;
} cml_lbfgs_options;

cml_lbfgs_options cml_logistic_regression_default_lbfgs_options(void);

/*
 * Fit the same unregularized loss with L-BFGS and a backtracking line search.
 * Starts at zero. NULL options select the defaults. The iteration limit must
 * be positive and the gradient tolerance finite and nonnegative.
 * A failed fit preserves the previous model and leaves info unchanged.
 */
cml_status cml_logistic_regression_fit_lbfgs(cml_logistic_regression *model,
                                            const cml_matrix *features,
                                            const cml_vector *labels,
                                            const cml_lbfgs_options *options,
                                            cml_fit_info *info);

/*
 * Writes one class-1 probability per row. Capacity is measured in doubles.
 * The output buffer is unchanged on failure.
 */
cml_status cml_logistic_regression_predict_proba(const cml_logistic_regression *model,
                                                const cml_matrix *features,
                                                double *out, size_t capacity);

/*
 * Writes 1 at a probability of 0.5 or higher, and 0 otherwise.
 * Capacity is measured in ints and must cover all rows.
 * The output buffer is unchanged on failure.
 */
cml_status cml_logistic_regression_predict(const cml_logistic_regression *model,
                                          const cml_matrix *features,
                                          int *out, size_t capacity);

/*
 * Capacity must cover one weight per training feature. Weights and bias
 * use separate output storage. Both outputs are unchanged on failure.
 */
cml_status cml_logistic_regression_get_parameters(const cml_logistic_regression *model,
                                                 double *weights, size_t capacity,
                                                 double *bias);

#endif
