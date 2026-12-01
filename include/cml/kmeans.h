#ifndef CML_KMEANS_H
#define CML_KMEANS_H

#include <stdint.h>

#include <cml/data.h>
#include <cml/training.h>

typedef struct cml_kmeans cml_kmeans;

typedef struct {
    size_t clusters;
    size_t max_iterations;
    double tolerance;
    uint64_t seed;
} cml_kmeans_options;

/* Creation assigns *out on success only. Destruction clears the owning pointer. */
cml_status cml_kmeans_create(cml_kmeans **out);
void cml_kmeans_destroy(cml_kmeans **model);

cml_kmeans_options cml_kmeans_default_options(void);

/*
 * Fit samples distinct feature rows by index using the seed. Cluster count is
 * between 1 and the number of rows. The iteration limit is positive and the
 * Euclidean center-movement tolerance is finite and nonnegative. NULL options
 * select the defaults. A cluster with no assignments keeps its previous center.
 *
 * Optional info reports the number of center updates and why fit stopped.
 * Reaching the limit with finite results is successful. On failure the prior
 * model and info are preserved.
 */
cml_status cml_kmeans_fit(cml_kmeans *model, const cml_matrix *features,
                          const cml_kmeans_options *options, cml_fit_info *info);

/*
 * Writes one zero-based center index per row, using the smaller index on ties.
 * Capacity is measured in size_t entries. The output buffer is unchanged on failure.
 */
cml_status cml_kmeans_predict(const cml_kmeans *model, const cml_matrix *features,
                              size_t *out, size_t capacity);

/* Returns an owning copy with one row per center. Release it with cml_matrix_destroy. */
cml_status cml_kmeans_get_centers(const cml_kmeans *model, cml_matrix **out);

/* Returns the training sum of squared distances to the final nearest centers. */
cml_status cml_kmeans_get_inertia(const cml_kmeans *model, double *out);

#endif
