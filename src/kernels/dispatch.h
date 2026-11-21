#ifndef CML_KERNELS_DISPATCH_H
#define CML_KERNELS_DISPATCH_H

#include <stddef.h>

typedef struct {
    double (*dot)(const double *, const double *, size_t);
    void (*axpy)(double *, const double *, double, size_t);
    double (*squared_distance)(const double *, const double *, size_t);
    const char *name;
} cml_kernels;

/* Resolve once per fit or prediction. Unknown or unavailable modes use C. */
const cml_kernels *cml_get_kernels(void);

/* Returns NULL unless the build, CPU, and OS all support the AVX2 kernels. */
const cml_kernels *cml_get_avx2_kernels(void);

#endif
