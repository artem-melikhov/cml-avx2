#ifndef CML_DATA_INTERNAL_H
#define CML_DATA_INTERNAL_H

#include <cml/data.h>

struct cml_vector {
    size_t size;
    double data[];
};

struct cml_matrix {
    size_t rows;
    size_t columns;
    double data[];
};

#endif
