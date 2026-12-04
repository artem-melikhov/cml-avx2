#define _POSIX_C_SOURCE 200809L
#include "profile_phases.h"

#include <errno.h>
#include <inttypes.h>
#include <time.h>

static int profiling;
static int profile_error;
static uint64_t window_start;
static uint64_t total_nanoseconds;
static uint64_t phase_nanoseconds[CML_PROFILE_PHASE_COUNT];

static int monotonic_nanoseconds(uint64_t *result)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time) != 0) {
        return -1;
    }
    *result = (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
    return 0;
}

int cml_profile_start(void)
{
    if (profiling) {
        errno = EBUSY;
        return -1;
    }
    if (monotonic_nanoseconds(&window_start) != 0) {
        return -1;
    }
    for (size_t phase = 0; phase < CML_PROFILE_PHASE_COUNT; ++phase) {
        phase_nanoseconds[phase] = 0;
    }
    total_nanoseconds = 0;
    profile_error = 0;
    profiling = 1;
    return 0;
}

int cml_profile_stop(void)
{
    if (!profiling) {
        errno = EINVAL;
        return -1;
    }

    profiling = 0;
    uint64_t finished;
    if (monotonic_nanoseconds(&finished) != 0) {
        return -1;
    }
    if (profile_error != 0) {
        errno = profile_error;
        return -1;
    }
    total_nanoseconds = finished - window_start;
    return 0;
}

uint64_t cml_profile_phase_begin(void)
{
    uint64_t started;
    if (!profiling || profile_error != 0) {
        return UINT64_MAX;
    }
    if (monotonic_nanoseconds(&started) != 0) {
        profile_error = errno;
        return UINT64_MAX;
    }
    return started;
}

void cml_profile_phase_end(cml_profile_phase phase, uint64_t started)
{
    if (!profiling || profile_error != 0 || started == UINT64_MAX) {
        return;
    }
    uint64_t finished;
    if (monotonic_nanoseconds(&finished) != 0) {
        profile_error = errno;
        return;
    }
    phase_nanoseconds[phase] += finished - started;
}

static void print_phase(FILE *out, const char *name, uint64_t nanoseconds)
{
    double share = total_nanoseconds > 0
        ? 100.0 * (double)nanoseconds / (double)total_nanoseconds
        : 0.0;
    fprintf(out, "%s,%" PRIu64 ",%.2f\n", name, nanoseconds, share);
}

void cml_profile_print(FILE *out)
{
    const char *names[CML_PROFILE_PHASE_COUNT] = {
        [CML_PROFILE_MATVEC] = "matvec",
        [CML_PROFILE_GRADIENT] = "gradient",
        [CML_PROFILE_CLUSTER_SUMS] = "cluster_sums",
        [CML_PROFILE_ASSIGN] = "assign",
    };
    uint64_t measured = 0;
    fprintf(out, "profile_total_ns,%" PRIu64 "\n", total_nanoseconds);
    fprintf(out, "profile_phase,ns,share_pct\n");
    for (size_t phase = 0; phase < CML_PROFILE_PHASE_COUNT; ++phase) {
        print_phase(out, names[phase], phase_nanoseconds[phase]);
        measured += phase_nanoseconds[phase];
    }
    uint64_t other = measured < total_nanoseconds ? total_nanoseconds - measured : 0;
    print_phase(out, "other", other);
}
