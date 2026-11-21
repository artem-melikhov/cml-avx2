#include "data_internal.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static cml_status allocate_data(size_t header_size, size_t count, void **out)
{
    if (count > (SIZE_MAX - header_size) / sizeof(double)) {
        return CML_ERROR_OVERFLOW;
    }

    void *memory = calloc(1, header_size + count * sizeof(double));
    if (memory == NULL) {
        return CML_ERROR_OUT_OF_MEMORY;
    }

    *out = memory;
    return CML_OK;
}

cml_status cml_vector_create(size_t size, cml_vector **out)
{
    if (size == 0 || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    void *memory;
    cml_status status = allocate_data(sizeof(cml_vector), size, &memory);
    if (status != CML_OK) {
        return status;
    }

    cml_vector *vector = memory;
    vector->size = size;
    *out = vector;
    return CML_OK;
}

void cml_vector_destroy(cml_vector **vector)
{
    if (vector != NULL) {
        free(*vector);
        *vector = NULL;
    }
}

size_t cml_vector_size(const cml_vector *vector)
{
    return vector == NULL ? 0 : vector->size;
}

cml_status cml_vector_get(const cml_vector *vector, size_t index, double *out)
{
    if (vector == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (index >= vector->size) {
        return CML_ERROR_OUT_OF_RANGE;
    }

    *out = vector->data[index];
    return CML_OK;
}

cml_status cml_vector_set(cml_vector *vector, size_t index, double value)
{
    if (vector == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (index >= vector->size) {
        return CML_ERROR_OUT_OF_RANGE;
    }

    vector->data[index] = value;
    return CML_OK;
}

cml_status cml_vector_copy_from(cml_vector *vector, const double *values, size_t count)
{
    if (vector == NULL || values == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (count != vector->size) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    memcpy(vector->data, values, count * sizeof(double));
    return CML_OK;
}

cml_status cml_vector_copy_to(const cml_vector *vector, double *values, size_t capacity)
{
    if (vector == NULL || values == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (capacity < vector->size) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    memcpy(values, vector->data, vector->size * sizeof(double));
    return CML_OK;
}

cml_status cml_matrix_create(size_t rows, size_t columns, cml_matrix **out)
{
    if (rows == 0 || columns == 0 || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (rows > SIZE_MAX / columns) {
        return CML_ERROR_OVERFLOW;
    }

    void *memory;
    cml_status status = allocate_data(sizeof(cml_matrix), rows * columns, &memory);
    if (status != CML_OK) {
        return status;
    }

    cml_matrix *matrix = memory;
    matrix->rows = rows;
    matrix->columns = columns;
    *out = matrix;
    return CML_OK;
}

void cml_matrix_destroy(cml_matrix **matrix)
{
    if (matrix != NULL) {
        free(*matrix);
        *matrix = NULL;
    }
}

size_t cml_matrix_rows(const cml_matrix *matrix)
{
    return matrix == NULL ? 0 : matrix->rows;
}

size_t cml_matrix_columns(const cml_matrix *matrix)
{
    return matrix == NULL ? 0 : matrix->columns;
}

cml_status cml_matrix_get(const cml_matrix *matrix, size_t row, size_t column, double *out)
{
    if (matrix == NULL || out == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (row >= matrix->rows || column >= matrix->columns) {
        return CML_ERROR_OUT_OF_RANGE;
    }

    *out = matrix->data[row * matrix->columns + column];
    return CML_OK;
}

cml_status cml_matrix_set(cml_matrix *matrix, size_t row, size_t column, double value)
{
    if (matrix == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (row >= matrix->rows || column >= matrix->columns) {
        return CML_ERROR_OUT_OF_RANGE;
    }

    matrix->data[row * matrix->columns + column] = value;
    return CML_OK;
}

cml_status cml_matrix_copy_from(cml_matrix *matrix, const double *values, size_t count)
{
    if (matrix == NULL || values == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }
    if (count != matrix->rows * matrix->columns) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    memcpy(matrix->data, values, count * sizeof(double));
    return CML_OK;
}

cml_status cml_matrix_copy_to(const cml_matrix *matrix, double *values, size_t capacity)
{
    if (matrix == NULL || values == NULL) {
        return CML_ERROR_INVALID_ARGUMENT;
    }

    size_t count = matrix->rows * matrix->columns;
    if (capacity < count) {
        return CML_ERROR_DIMENSION_MISMATCH;
    }

    memcpy(values, matrix->data, count * sizeof(double));
    return CML_OK;
}
