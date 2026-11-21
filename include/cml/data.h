#ifndef CML_DATA_H
#define CML_DATA_H

#include <stddef.h>

#include <cml/status.h>

typedef struct cml_vector cml_vector;
typedef struct cml_matrix cml_matrix;

/*
 * Create an owning object with positive dimensions and zero-filled elements.
 * Creation assigns *out on success only. Release any previous object first.
 * Destruction sets the owning pointer to NULL and accepts NULL or *object == NULL.
 * Size queries return 0 for NULL. Element indices are zero-based.
 * On error, get/set and copy functions leave their outputs unchanged.
 */
cml_status cml_vector_create(size_t size, cml_vector **out);
void cml_vector_destroy(cml_vector **vector);
size_t cml_vector_size(const cml_vector *vector);
cml_status cml_vector_get(const cml_vector *vector, size_t index, double *out);
cml_status cml_vector_set(cml_vector *vector, size_t index, double value);

/* Input count must equal the vector size. Output capacity must be at least that size. */
cml_status cml_vector_copy_from(cml_vector *vector, const double *values, size_t count);
cml_status cml_vector_copy_to(const cml_vector *vector, double *values, size_t capacity);

cml_status cml_matrix_create(size_t rows, size_t columns, cml_matrix **out);
void cml_matrix_destroy(cml_matrix **matrix);
size_t cml_matrix_rows(const cml_matrix *matrix);
size_t cml_matrix_columns(const cml_matrix *matrix);
cml_status cml_matrix_get(const cml_matrix *matrix, size_t row, size_t column, double *out);
cml_status cml_matrix_set(cml_matrix *matrix, size_t row, size_t column, double value);

/*
 * Arrays use row-major order. Input count must equal rows * columns.
 * Output capacity must be at least rows * columns.
 */
cml_status cml_matrix_copy_from(cml_matrix *matrix, const double *values, size_t count);
cml_status cml_matrix_copy_to(const cml_matrix *matrix, double *values, size_t capacity);

#endif
