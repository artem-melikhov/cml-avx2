cmake_minimum_required(VERSION 3.20)
project(cml_consumer LANGUAGES C)

find_package(cml 0.1 CONFIG REQUIRED)

# This project uses only the installed public headers and library.
foreach(model IN ITEMS linear_regression logistic_regression kmeans)
    add_executable(example_${model} ../${model}.c)
    target_link_libraries(example_${model} PRIVATE cml::cml)
    set_target_properties(example_${model} PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
endforeach()
