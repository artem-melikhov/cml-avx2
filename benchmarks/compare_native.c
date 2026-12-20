#define _POSIX_C_SOURCE 200809L
#include <gsl/gsl_blas.h>
#include <gsl/gsl_multifit.h>
#include <linear.h>
#include <vl/kmeans.h>

#include <cml/cml.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TRAIN = 8192, TEST = 4096, DIM = 128, K = 8, REPEATS = 9, BATCH = 32 };
static const uint64_t seed = UINT64_C(20261223);

typedef enum { LINEAR, LOGISTIC, CLUSTER } model_kind;
typedef enum { SCALAR, AVX2, EXTERNAL, VARIANTS } variant;

typedef struct {
    model_kind kind;
    double *train, *test, *y, *truth;
    double *prediction, *expected;
    size_t *labels, *expected_labels;
    vl_uint32 *vl_labels;
    cml_matrix *cml_train, *cml_test;
    cml_vector *cml_y;
    cml_linear_regression *linear;
    cml_logistic_regression *logistic;
    cml_kmeans *cluster;
    gsl_matrix *design, *design_test, *cov;
    gsl_vector *coefficients;
    gsl_multifit_linear_workspace *workspace;
    struct feature_node *nodes_train, *nodes_test;
    struct problem problem;
    struct parameter parameter;
    struct model *liblinear;
    struct model shared_logistic;
    int classes[2];
    double parameters[DIM + 1], centers[K * DIM], initial[K * DIM];
    VlKMeans *vl;
} experiment;

static void require(int ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "%s failed\n", what);
        exit(EXIT_FAILURE);
    }
}

#define CML(call) require((call) == CML_OK, #call)

static void *allocate(size_t count, size_t size)
{
    void *p = calloc(count, size);
    require(p != NULL, "allocation");
    return p;
}

static uint64_t next_random(uint64_t *state)
{
    uint64_t x = (*state += UINT64_C(0x9e3779b97f4a7c15));
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static double uniform(uint64_t *state)
{
    return (double)(next_random(state) >> 11) * 0x1.0p-53;
}

static double sigmoid(double score)
{
    const double e = exp(-fabs(score));
    return score >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
}

static void generate(model_kind kind, double *x, double *y, size_t rows, uint64_t *state)
{
    for (size_t i = 0; i < rows; ++i) {
        size_t group = next_random(state) % K;
        double score = 0.25;
        for (size_t j = 0; j < DIM; ++j) {
            double value = 2.0 * uniform(state) - 1.0;
            if (kind == CLUSTER) {
                value += j % K == group ? 2.0 : 0.0;
            }
            x[i * DIM + j] = value;
            score += value * 0.12 * ((double)(j % 7) - 3.0);
        }
        double noise = uniform(state);
        if (kind == CLUSTER) {
            y[i] = (double)group;
        } else if (kind == LOGISTIC) {
            y[i] = noise < sigmoid(score);
        } else {
            y[i] = score + noise - 0.5;
        }
    }
}

/* Match the initial rows selected by CML's seeded partial shuffle. */
static void starting_centers(experiment *e)
{
    size_t indices[TRAIN];
    uint64_t state = seed;
    for (size_t i = 0; i < TRAIN; ++i) {
        indices[i] = i;
    }
    for (size_t i = 0; i < K; ++i) {
        const uint64_t bound = TRAIN - i;
        const uint64_t limit = (UINT64_MAX - bound + 1) % bound;
        uint64_t random;
        do {
            random = next_random(&state);
        } while (random < limit);
        const size_t slot = i + random % bound;
        const size_t row = indices[slot];
        indices[slot] = indices[i];
        indices[i] = row;
        memcpy(e->initial + i * DIM, e->train + row * DIM, DIM * sizeof(double));
    }
}

static void fill_design(gsl_matrix *dst, const double *src)
{
    for (size_t i = 0; i < dst->size1; ++i) {
        for (size_t j = 0; j < DIM; ++j) {
            gsl_matrix_set(dst, i, j, src[i * DIM + j]);
        }
        gsl_matrix_set(dst, i, DIM, 1.0);
    }
}

static void fill_nodes(struct feature_node *dst, const double *src, size_t rows)
{
    for (size_t i = 0; i < rows; ++i) {
        struct feature_node *row = dst + i * (DIM + 2);
        for (int j = 0; j < DIM; ++j) {
            row[j] = (struct feature_node){j + 1, src[i * DIM + (size_t)j]};
        }
        row[DIM] = (struct feature_node){DIM + 1, 1.0};
        row[DIM + 1] = (struct feature_node){-1, 0.0};
    }
}

static void ignore_liblinear_output(const char *text)
{
    (void)text;
}

static void setup(experiment *e, model_kind kind)
{
    e->kind = kind;
    e->train = allocate(TRAIN * DIM, sizeof(double));
    e->test = allocate(TEST * DIM, sizeof(double));
    e->y = allocate(TRAIN, sizeof(double));
    e->truth = allocate(TEST, sizeof(double));
    e->prediction = allocate(TEST, sizeof(double));
    e->expected = allocate(TEST, sizeof(double));
    uint64_t state = seed;
    generate(kind, e->train, e->y, TRAIN, &state);
    generate(kind, e->test, e->truth, TEST, &state);
    CML(cml_matrix_create(TRAIN, DIM, &e->cml_train));
    CML(cml_matrix_create(TEST, DIM, &e->cml_test));
    CML(cml_matrix_copy_from(e->cml_train, e->train, TRAIN * DIM));
    CML(cml_matrix_copy_from(e->cml_test, e->test, TEST * DIM));
    if (kind != CLUSTER) {
        CML(cml_vector_create(TRAIN, &e->cml_y));
        CML(cml_vector_copy_from(e->cml_y, e->y, TRAIN));
    }
    if (kind == LINEAR) {
        CML(cml_linear_regression_create(&e->linear));
        e->design = gsl_matrix_alloc(TRAIN, DIM + 1);
        e->design_test = gsl_matrix_alloc(TEST, DIM + 1);
        e->cov = gsl_matrix_alloc(DIM + 1, DIM + 1);
        e->coefficients = gsl_vector_alloc(DIM + 1);
        e->workspace = gsl_multifit_linear_alloc(TRAIN, DIM + 1);
        require(e->design && e->design_test && e->cov && e->coefficients && e->workspace,
                "GSL workspace");
        fill_design(e->design, e->train);
        fill_design(e->design_test, e->test);
    } else if (kind == LOGISTIC) {
        CML(cml_logistic_regression_create(&e->logistic));
        e->nodes_train = allocate(TRAIN * (DIM + 2), sizeof(*e->nodes_train));
        e->nodes_test = allocate(TEST * (DIM + 2), sizeof(*e->nodes_test));
        fill_nodes(e->nodes_train, e->train, TRAIN);
        fill_nodes(e->nodes_test, e->test, TEST);
        e->problem = (struct problem){.l = TRAIN, .n = DIM + 1, .bias = 1.0, .y = e->y,
                                     .x = allocate(TRAIN, sizeof(*e->problem.x))};
        for (size_t i = 0; i < TRAIN; ++i) {
            e->problem.x[i] = e->nodes_train + i * (DIM + 2);
        }
        e->parameter = (struct parameter){.solver_type = L2R_LR, .eps = 1e-5, .C = 1.0};
        const char *error = check_parameter(&e->problem, &e->parameter);
        if (error != NULL) {
            fprintf(stderr, "%s\n", error);
            exit(EXIT_FAILURE);
        }
        set_print_string_function(ignore_liblinear_output);
        e->classes[0] = 1;
        e->classes[1] = 0;
        e->shared_logistic = (struct model){.param = e->parameter, .nr_class = 2,
            .nr_feature = DIM, .w = e->parameters, .label = e->classes, .bias = 1.0};
    } else {
        CML(cml_kmeans_create(&e->cluster));
        e->labels = allocate(TEST, sizeof(*e->labels));
        e->expected_labels = allocate(TEST, sizeof(*e->expected_labels));
        e->vl_labels = allocate(TEST, sizeof(*e->vl_labels));
        vl_set_num_threads(1);
        e->vl = vl_kmeans_new(VL_TYPE_DOUBLE, VlDistanceL2);
        require(e->vl != NULL, "VLFeat model");
        vl_kmeans_set_algorithm(e->vl, VlKMeansLloyd);
        vl_kmeans_set_max_num_iterations(e->vl, 100);
        vl_kmeans_set_min_energy_variation(e->vl, 0.0);
        starting_centers(e);
    }
}

static void finish(experiment *e)
{
    if (e->kind == LINEAR) {
        gsl_multifit_linear_free(e->workspace);
        gsl_vector_free(e->coefficients);
        gsl_matrix_free(e->cov);
        gsl_matrix_free(e->design_test);
        gsl_matrix_free(e->design);
    } else if (e->kind == LOGISTIC) {
        free_and_destroy_model(&e->liblinear);
        free(e->problem.x);
        free(e->nodes_test);
        free(e->nodes_train);
    } else {
        vl_kmeans_delete(e->vl);
    }
    cml_linear_regression_destroy(&e->linear);
    cml_logistic_regression_destroy(&e->logistic);
    cml_kmeans_destroy(&e->cluster);
    cml_vector_destroy(&e->cml_y);
    cml_matrix_destroy(&e->cml_train);
    cml_matrix_destroy(&e->cml_test);
    free(e->vl_labels);
    free(e->labels);
    free(e->expected_labels);
    free(e->expected);
    free(e->prediction);
    free(e->truth);
    free(e->y);
    free(e->test);
    free(e->train);
}

static double now_ms(void)
{
    struct timespec value;
    require(clock_gettime(CLOCK_MONOTONIC, &value) == 0, "clock_gettime");
    return 1000.0 * (double)value.tv_sec + 1e-6 * (double)value.tv_nsec;
}

static void select_backend(variant mode)
{
    if (mode != EXTERNAL) {
        require(setenv("CML_BACKEND", mode == SCALAR ? "scalar" : "avx2", 1) == 0, "setenv");
    }
}

static double fit(experiment *e, variant mode)
{
    select_backend(mode);
    const cml_gradient_descent_options gd = {0.5, 500, 1e-7};
    const cml_lbfgs_options lbfgs = {500, 1e-7};
    const cml_kmeans_options kmeans = {K, 100, 0.0, seed};
    gsl_vector_const_view y = gsl_vector_const_view_array(e->y, TRAIN);
    if (mode == EXTERNAL && e->kind == LOGISTIC) {
        free_and_destroy_model(&e->liblinear);
    }
    double start = now_ms();
    if (mode != EXTERNAL) {
        if (e->kind == LINEAR) {
            CML(cml_linear_regression_fit(e->linear, e->cml_train, e->cml_y, &gd, NULL));
        } else if (e->kind == LOGISTIC) {
            CML(cml_logistic_regression_fit_lbfgs(e->logistic, e->cml_train, e->cml_y, &lbfgs, NULL));
        } else {
            CML(cml_kmeans_fit(e->cluster, e->cml_train, &kmeans, NULL));
        }
    } else if (e->kind == LINEAR) {
        double chisq;
        require(gsl_multifit_linear(e->design, &y.vector, e->coefficients, e->cov,
                                    &chisq, e->workspace) == GSL_SUCCESS, "gsl_multifit_linear");
    } else if (e->kind == LOGISTIC) {
        e->liblinear = train(&e->problem, &e->parameter);
        require(e->liblinear != NULL, "LIBLINEAR train");
    } else {
        vl_kmeans_set_centers(e->vl, e->initial, DIM, K);
        require(isfinite(vl_kmeans_refine_centers(e->vl, e->train, TRAIN)), "VLFeat fit");
    }
    return now_ms() - start;
}

static void run_prediction(experiment *e, variant mode, int shared)
{
    if (mode != EXTERNAL) {
        if (e->kind == LINEAR) {
            CML(cml_linear_regression_predict(e->linear, e->cml_test, e->prediction, TEST));
        } else if (e->kind == LOGISTIC) {
            CML(cml_logistic_regression_predict_proba(e->logistic, e->cml_test, e->prediction, TEST));
        } else {
            CML(cml_kmeans_predict(e->cluster, e->cml_test, e->labels, TEST));
        }
    } else if (e->kind == LINEAR) {
        gsl_vector_view out = gsl_vector_view_array(e->prediction, TEST);
        require(gsl_blas_dgemv(CblasNoTrans, 1.0, e->design_test, e->coefficients,
                               0.0, &out.vector) == GSL_SUCCESS, "GSL predict");
    } else if (e->kind == LOGISTIC) {
        const struct model *m = shared ? &e->shared_logistic : e->liblinear;
        const size_t positive = m->label[0] == 1 ? 0 : 1;
        for (size_t i = 0; i < TEST; ++i) {
            double p[2];
            predict_probability(m, e->nodes_test + i * (DIM + 2), p);
            e->prediction[i] = p[positive];
        }
    } else {
        vl_kmeans_quantize(e->vl, e->vl_labels, NULL, e->test, TEST);
    }
}

static const double *cluster_centers(experiment *e, variant mode)
{
    if (mode == EXTERNAL) {
        return vl_kmeans_get_centers(e->vl);
    }
    cml_matrix *matrix = NULL;
    CML(cml_kmeans_get_centers(e->cluster, &matrix));
    CML(cml_matrix_copy_to(matrix, e->centers, K * DIM));
    cml_matrix_destroy(&matrix);
    return e->centers;
}

/* RMSE for linear regression, log loss and accuracy for logistic regression,
   mean squared distance to the assigned center for K-means. */
static void quality(experiment *e, variant mode, double *primary, double *secondary)
{
    run_prediction(e, mode, 0);
    const double *centers = e->kind == CLUSTER ? cluster_centers(e, mode) : NULL;
    double sum = 0.0;
    size_t correct = 0;
    for (size_t i = 0; i < TEST; ++i) {
        if (e->kind == LINEAR) {
            double error = e->prediction[i] - e->truth[i];
            sum += error * error;
        } else if (e->kind == LOGISTIC) {
            double p = e->prediction[i];
            correct += (p >= 0.5) == (e->truth[i] == 1.0);
            sum -= log(fmax(e->truth[i] == 1.0 ? p : 1.0 - p, 1e-15));
        } else {
            const size_t label = mode == EXTERNAL ? e->vl_labels[i] : e->labels[i];
            require(label < K, "cluster index");
            for (size_t j = 0; j < DIM; ++j) {
                double delta = e->test[i * DIM + j] - centers[label * DIM + j];
                sum += delta * delta;
            }
        }
    }
    *primary = e->kind == LINEAR ? sqrt(sum / TEST) : sum / TEST;
    *secondary = e->kind == LOGISTIC ? (double)correct / TEST : NAN;
    require(isfinite(*primary), "test quality");
}

static void share_parameters(experiment *e)
{
    (void)fit(e, AVX2);
    if (e->kind == LINEAR) {
        CML(cml_linear_regression_get_parameters(e->linear, e->parameters, DIM, &e->parameters[DIM]));
        for (size_t j = 0; j <= DIM; ++j) {
            gsl_vector_set(e->coefficients, j, e->parameters[j]);
        }
    } else if (e->kind == LOGISTIC) {
        CML(cml_logistic_regression_get_parameters(e->logistic, e->parameters, DIM, &e->parameters[DIM]));
    } else {
        const double *centers = cluster_centers(e, AVX2);
        vl_kmeans_set_centers(e->vl, centers, DIM, K);
    }
    run_prediction(e, AVX2, 1);
    memcpy(e->expected, e->prediction, TEST * sizeof(double));
    if (e->kind == CLUSTER) {
        memcpy(e->expected_labels, e->labels, TEST * sizeof(size_t));
    }
}

static void match_predictions(experiment *e, variant mode)
{
    select_backend(mode);
    run_prediction(e, mode, 1);
    for (size_t i = 0; i < TEST; ++i) {
        if (e->kind == CLUSTER) {
            size_t label = mode == EXTERNAL ? e->vl_labels[i] : e->labels[i];
            require(label == e->expected_labels[i], "cluster assignment agreement");
        } else {
            require(fabs(e->expected[i] - e->prediction[i]) <=
                    1e-10 + 1e-10 * fabs(e->expected[i]), "prediction agreement");
        }
    }
}

static int compare_times(const void *p, const void *q)
{
    const double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}

static void report(model_kind model, const char *operation, double times[VARIANTS][REPEATS],
                   const double *primary, const double *secondary)
{
    const char *names[] = {"linear", "logistic", "kmeans"};
    const char *baselines[] = {"GSL", "LIBLINEAR", "VLFeat"};
    const char *variants[] = {"CML-C", "CML-AVX2", baselines[model]};
    for (size_t i = 0; i < VARIANTS; ++i) {
        qsort(times[i], REPEATS, sizeof(double), compare_times);
        printf("%s,%s,%s,%.6f,%.6f,%.6f", names[model], operation, variants[i],
               times[i][REPEATS / 2], times[i][0], times[i][REPEATS - 1]);
        if (primary != NULL) {
            printf(",%.8f,", primary[i]);
            if (isfinite(secondary[i])) {
                printf("%.8f", secondary[i]);
            }
        } else {
            printf(",,");
        }
        putchar('\n');
    }
}

static void run(model_kind kind)
{
    experiment e = {0};
    setup(&e, kind);
    double times[VARIANTS][REPEATS];
    double primary[VARIANTS], secondary[VARIANTS];
    for (size_t round = 0; round <= REPEATS; ++round) {
        for (size_t i = 0; i < VARIANTS; ++i) {
            variant mode = (variant)((round + i) % VARIANTS);
            double ms = fit(&e, mode);
            if (round > 0) {
                times[mode][round - 1] = ms;
            }
            if (round == REPEATS) {
                quality(&e, mode, &primary[mode], &secondary[mode]);
            }
        }
    }
    report(kind, "fit", times, primary, secondary);
    share_parameters(&e);
    for (size_t round = 0; round < REPEATS; ++round) {
        for (size_t i = 0; i < VARIANTS; ++i) {
            variant mode = (variant)((round + i) % VARIANTS);
            match_predictions(&e, mode); /* Also warm up the next measured batch. */
            const double start = now_ms();
            for (size_t j = 0; j < BATCH; ++j) {
                run_prediction(&e, mode, 1);
            }
            times[mode][round] = (now_ms() - start) / BATCH;
        }
    }
    report(kind, kind == LOGISTIC ? "predict_proba" : "predict", times, NULL, NULL);
    finish(&e);
}

int main(void)
{
    puts("model,operation,implementation,median_ms,min_ms,max_ms,test_error,accuracy");
    run(LINEAR);
    run(LOGISTIC);
    run(CLUSTER);
    return EXIT_SUCCESS;
}
