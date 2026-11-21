#ifndef CML_TEST_CHECK_H
#define CML_TEST_CHECK_H

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);      \
            return EXIT_FAILURE;                                                \
        }                                                                       \
    } while (0)

#endif
