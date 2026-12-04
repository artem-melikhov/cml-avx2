#include "dispatch.h"

#include <stdlib.h>
#include <string.h>

#include "scalar.h"

#ifdef CML_HAVE_AVX2
#include <cpuid.h>
#include <stdbool.h>
#include <stdatomic.h>

double cml_dot_avx2(const double *left, const double *right, size_t count);
void cml_axpy_avx2(double *y, const double *x, double alpha, size_t count);
double cml_squared_distance_avx2(const double *left, const double *right, size_t count);

static const cml_kernels avx2_kernels = {
    cml_dot_avx2, cml_axpy_avx2, cml_squared_distance_avx2, "avx2"
};

static bool cpu_supports_avx2(void)
{
    unsigned int eax, ebx, ecx, edx;
    if (__get_cpuid_max(0, NULL) < 7) {
        return false;
    }
    __cpuid(1, eax, ebx, ecx, edx);
    const unsigned int avx_state = (1u << 28) | (1u << 27);
    if ((ecx & avx_state) != avx_state) {
        return false;
    }

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    if ((ebx & (1u << 5)) == 0) {
        return false;
    }

    /* OSXSAVE permits XGETBV. XCR0 must enable both XMM and YMM state. */
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (eax & 0x6u) == 0x6u;
}
#endif

static const cml_kernels scalar_kernels = {
    cml_dot_scalar, cml_axpy_scalar, cml_squared_distance_scalar, "scalar"
};

const cml_kernels *cml_get_avx2_kernels(void)
{
#ifdef CML_HAVE_AVX2
    enum { UNKNOWN, UNAVAILABLE, AVAILABLE };
    static atomic_int support = UNKNOWN;
    int result = atomic_load_explicit(&support, memory_order_relaxed);
    if (result == UNKNOWN) {
        result = cpu_supports_avx2() ? AVAILABLE : UNAVAILABLE;
        atomic_store_explicit(&support, result, memory_order_relaxed);
    }
    return result == AVAILABLE ? &avx2_kernels : NULL;
#else
    return NULL;
#endif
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
