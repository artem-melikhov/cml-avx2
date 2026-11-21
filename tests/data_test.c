#include <stdint.h>
#include <stdlib.h>

#include <cml/cml.h>

#include "check.h"

static int test_vector(void)
{
    cml_vector *vector = NULL;
    double value = -1.0;
    double source[] = {1.0, -2.0, 3.0};
    double output[] = {-1.0, -1.0, -1.0, -1.0};

    CHECK(cml_vector_create(3, &vector) == CML_OK);
    CHECK(cml_vector_size(vector) == 3);
    CHECK(cml_vector_get(vector, 2, &value) == CML_OK && value == 0.0);

    CHECK(cml_vector_copy_from(vector, source, 3) == CML_OK);
    source[1] = 99.0;
    CHECK(cml_vector_get(vector, 1, &value) == CML_OK && value == -2.0);
    CHECK(cml_vector_set(vector, 2, 4.0) == CML_OK);

    CHECK(cml_vector_copy_from(vector, source, 2) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_vector_copy_to(vector, output, 2) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(output[0] == -1.0);
    CHECK(cml_vector_copy_to(vector, output, 4) == CML_OK);
    CHECK(output[0] == 1.0 && output[1] == -2.0 && output[2] == 4.0 && output[3] == -1.0);
    output[1] = 99.0;
    CHECK(cml_vector_get(vector, 1, &value) == CML_OK && value == -2.0);

    CHECK(cml_vector_get(vector, 3, &value) == CML_ERROR_OUT_OF_RANGE && value == -2.0);
    CHECK(cml_vector_set(vector, SIZE_MAX, 5.0) == CML_ERROR_OUT_OF_RANGE);
    CHECK(cml_vector_create(0, &vector) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_vector_create(SIZE_MAX, &vector) == CML_ERROR_OVERFLOW);
    CHECK(cml_vector_create(3, NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_vector_get(vector, 1, NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_vector_copy_from(vector, NULL, 3) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_vector_copy_to(vector, NULL, 3) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_vector_get(vector, 2, &value) == CML_OK && value == 4.0);

    cml_vector_destroy(&vector);
    CHECK(vector == NULL && cml_vector_size(vector) == 0);
    cml_vector_destroy(&vector);
    cml_vector_destroy(NULL);
    return EXIT_SUCCESS;
}

static int test_matrix(void)
{
    cml_matrix *matrix = NULL;
    double value = -1.0;
    double source[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    double output[] = {-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0};

    CHECK(cml_matrix_create(2, 3, &matrix) == CML_OK);
    CHECK(cml_matrix_rows(matrix) == 2 && cml_matrix_columns(matrix) == 3);
    CHECK(cml_matrix_get(matrix, 1, 2, &value) == CML_OK && value == 0.0);

    CHECK(cml_matrix_copy_from(matrix, source, 6) == CML_OK);
    source[3] = 99.0;
    CHECK(cml_matrix_get(matrix, 0, 2, &value) == CML_OK && value == 3.0);
    CHECK(cml_matrix_get(matrix, 1, 0, &value) == CML_OK && value == 4.0);
    CHECK(cml_matrix_set(matrix, 1, 1, -5.0) == CML_OK);

    CHECK(cml_matrix_copy_from(matrix, source, 5) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(cml_matrix_copy_to(matrix, output, 5) == CML_ERROR_DIMENSION_MISMATCH);
    CHECK(output[0] == -1.0);
    CHECK(cml_matrix_copy_to(matrix, output, 7) == CML_OK);
    CHECK(output[0] == 1.0 && output[1] == 2.0 && output[2] == 3.0);
    CHECK(output[3] == 4.0 && output[4] == -5.0 && output[5] == 6.0 && output[6] == -1.0);

    CHECK(cml_matrix_get(matrix, 2, 0, &value) == CML_ERROR_OUT_OF_RANGE && value == 4.0);
    CHECK(cml_matrix_get(matrix, 0, 3, &value) == CML_ERROR_OUT_OF_RANGE);
    CHECK(cml_matrix_set(matrix, 0, 3, 99.0) == CML_ERROR_OUT_OF_RANGE);
    CHECK(cml_matrix_create(0, 3, &matrix) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_create(2, 0, &matrix) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_create(2, 3, NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_create(SIZE_MAX / 2 + 1, 2, &matrix) == CML_ERROR_OVERFLOW);
    CHECK(cml_matrix_create(SIZE_MAX, 1, &matrix) == CML_ERROR_OVERFLOW);
    CHECK(cml_matrix_get(matrix, 0, 0, NULL) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_copy_from(matrix, NULL, 6) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_copy_to(matrix, NULL, 6) == CML_ERROR_INVALID_ARGUMENT);
    CHECK(cml_matrix_get(matrix, 1, 0, &value) == CML_OK && value == 4.0);

    cml_matrix_destroy(&matrix);
    CHECK(matrix == NULL && cml_matrix_rows(matrix) == 0 && cml_matrix_columns(matrix) == 0);
    cml_matrix_destroy(&matrix);
    cml_matrix_destroy(NULL);
    return EXIT_SUCCESS;
}

int main(void)
{
    if (test_vector() != EXIT_SUCCESS || test_matrix() != EXIT_SUCCESS) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
