#include "dispatch.h"

#include <stdlib.h>
#include <string.h>

#include "scalar.h"



static const cml_kernels scalar_kernels = {
    cml_dot_scalar, cml_axpy_scalar, cml_squared_distance_scalar, "scalar"
};

const cml_kernels *cml_get_avx2_kernels(void)
{
    return NULL;

}

const cml_kernels *cml_get_kernels(void)
{
    const char *requested = getenv("CML_BACKEND");
    if (requested == NULL || strcmp(requested, "auto") == 0 ||
        strcmp(requested, "avx2") == 0) {
        const cml_kernels *kernels = cml_get_avx2_kernels();
        if (kernels != NULL) {
            return kernels;
        }
    }
    return &scalar_kernels;
}
