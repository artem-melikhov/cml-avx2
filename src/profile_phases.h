#ifndef CML_PROFILE_PHASES_H
#define CML_PROFILE_PHASES_H

#ifdef CML_BENCH_PHASE_PROFILE
#include <stdint.h>
#include <stdio.h>

typedef enum {
    CML_PROFILE_MATVEC,
    CML_PROFILE_GRADIENT,
    CML_PROFILE_CLUSTER_SUMS,
    CML_PROFILE_ASSIGN,
    CML_PROFILE_PHASE_COUNT
} cml_profile_phase;

int cml_profile_start(void);
int cml_profile_stop(void);
void cml_profile_print(FILE *out);
uint64_t cml_profile_phase_begin(void);
void cml_profile_phase_end(cml_profile_phase phase, uint64_t started);

#define CML_PROFILE_BEGIN() uint64_t cml_phase_started = cml_profile_phase_begin()
#define CML_PROFILE_END(phase) cml_profile_phase_end((phase), cml_phase_started)
#else
#define CML_PROFILE_BEGIN() ((void)0)
#define CML_PROFILE_END(phase) ((void)0)
#endif

#endif
