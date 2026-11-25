#ifndef CML_LINEAR_REGRESSION_H
#define CML_LINEAR_REGRESSION_H

#include <cml/data.h>
#include <cml/training.h>

typedef struct cml_linear_regression cml_linear_regression;

/* Creation assigns *out on success only. Destruction clears the owning pointer. */
cml_status cml_linear_regression_create(cml_linear_regression **out);
void cml_linear_regression_destroy(cml_linear_regression **model);

cml_gradient_descent_options cml_linear_regression_default_options(void);

/*
 * Fit starts at zero and reads one target per feature row. NULL options
 * select the defaults. The rate is positive and finite, max_iterations
 * is positive, and gradient_tolerance is finite and nonnegative.
 *
 * Optional info reports the number of parameter updates. Reaching the
 * limit with finite results is successful. On failure the prior model
 * and info are preserved.
 */
cml_status cml_linear_regression_fit(cml_linear_regression *model,
                                    const cml_matrix *features,
                                    const cml_vector *targets,
                                    const cml_gradient_descent_options *options,
                                    cml_fit_info *info);

/*
 * Capacity is measured in doubles and must cover one value per feature row.
 * The output buffer is unchanged on failure.
 */
cml_status cml_linear_regression_predict(const cml_linear_regression *model,
                                        const cml_matrix *features,
                                        double *out, size_t capacity);

/*
 * Capacity must cover one weight per training feature. Weights and bias
 * use separate output storage. Both outputs are unchanged on failure.
 */
cml_status cml_linear_regression_get_parameters(const cml_linear_regression *model,
                                               double *weights, size_t capacity,
                                               double *bias);

#endif
