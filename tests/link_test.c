#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cml/cml.h"

int main(int argc, char *argv[])
{
    if (argc != 2) {
        return EXIT_FAILURE;
    }

    const char *version = cml_version();
    if (version == NULL || strcmp(version, argv[1]) != 0) {
        fprintf(stderr, "Expected version %s, got %s\n",
                argv[1], version != NULL ? version : "(null)");
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
