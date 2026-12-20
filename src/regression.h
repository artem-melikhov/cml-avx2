#ifndef CML_REGRESSION_H
#define CML_REGRESSION_H

#include <cml/logistic_regression.h>

typedef struct {
    cml_vector *weights;
    double bias;
} cml_regression;

typedef enum {
    CML_REGRESSION_LINEAR,
    CML_REGRESSION_LOGISTIC
} cml_regression_kind;

cml_gradient_descent_options cml_regression_default_options(void);
cml_status cml_regression_fit(cml_regression *model, cml_regression_kind kind,
                              const cml_matrix *features, const cml_vector *targets,
                              const cml_gradient_descent_options *options,
                              cml_fit_info *info);
cml_status cml_regression_fit_lbfgs(cml_regression *model, const cml_matrix *features,
                                    const cml_vector *targets,
                                    const cml_lbfgs_options *options, cml_fit_info *info);

/* On success out owns the vector of finite scores. Capacity is in rows. */
cml_status cml_regression_scores(const cml_regression *model, const cml_matrix *features,
                                 size_t capacity, cml_vector **out);
cml_status cml_regression_get_parameters(const cml_regression *model, double *weights,
                                         size_t capacity, double *bias);
double cml_sigmoid(double value);

#endif
