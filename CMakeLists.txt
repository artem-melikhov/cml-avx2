cmake_minimum_required(VERSION 3.20)
project(cml VERSION 0.1.0 LANGUAGES C)

include(CTest)
option(CML_BUILD_EXAMPLES "Build the CML examples" OFF)
option(CML_BUILD_BENCHMARKS "Build the CML benchmarks" OFF)
option(CML_ENABLE_AVX2 "Build x86-64 AVX2 kernels on supported targets" ON)

if(CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
    add_compile_options("$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic>")
endif()

add_library(cml STATIC
    src/cml.c
    src/data.c
    src/kernels/dispatch.c
    src/kernels/scalar.c
    src/kmeans.c
    src/linalg.c
    src/linear_regression.c
    src/logistic_regression.c
    src/regression.c
)
add_library(cml::cml ALIAS cml)
target_include_directories(cml PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(cml PRIVATE "CML_VERSION=\"${PROJECT_VERSION}\"")
target_compile_features(cml PUBLIC c_std_11)
set_target_properties(cml PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(cml PRIVATE m)
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" cml_target_processor)
set(cml_have_avx2 FALSE)
if(CML_ENABLE_AVX2 AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND cml_target_processor MATCHES "^(x86_64|amd64)$"
        AND CMAKE_C_COMPILER_ID MATCHES "^(Clang|GNU)$")
    include(CheckLanguage)
    check_language(ASM)
    if(CMAKE_ASM_COMPILER)
        enable_language(ASM)
        target_sources(cml PRIVATE src/kernels/x86_64/reductions.S)
        target_compile_definitions(cml PRIVATE CML_HAVE_AVX2=1)
        set(cml_have_avx2 TRUE)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(cml_data_test tests/data_test.c)
    target_link_libraries(cml_data_test PRIVATE cml)
    target_include_directories(cml_data_test PRIVATE src)
    set_target_properties(cml_data_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.data COMMAND cml_data_test)
    add_executable(cml_kmeans_test tests/kmeans_test.c)
    target_link_libraries(cml_kmeans_test PRIVATE cml)
    target_include_directories(cml_kmeans_test PRIVATE src)
    set_target_properties(cml_kmeans_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.kmeans COMMAND cml_kmeans_test)
    add_executable(cml_linalg_test tests/linalg_test.c)
    target_link_libraries(cml_linalg_test PRIVATE cml)
    target_include_directories(cml_linalg_test PRIVATE src)
    set_target_properties(cml_linalg_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.linalg COMMAND cml_linalg_test)
    add_executable(cml_linear_regression_test tests/linear_regression_test.c)
    target_link_libraries(cml_linear_regression_test PRIVATE cml)
    target_include_directories(cml_linear_regression_test PRIVATE src)
    set_target_properties(cml_linear_regression_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.linear_regression COMMAND cml_linear_regression_test)
    add_executable(cml_link_test tests/link_test.c)
    target_link_libraries(cml_link_test PRIVATE cml)
    target_include_directories(cml_link_test PRIVATE src)
    set_target_properties(cml_link_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.link COMMAND cml_link_test "${PROJECT_VERSION}")
    add_executable(cml_logistic_regression_test tests/logistic_regression_test.c)
    target_link_libraries(cml_logistic_regression_test PRIVATE cml)
    target_include_directories(cml_logistic_regression_test PRIVATE src)
    set_target_properties(cml_logistic_regression_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.logistic_regression COMMAND cml_logistic_regression_test)
    add_executable(cml_dispatch_test tests/dispatch_test.c)
    target_include_directories(cml_dispatch_test PRIVATE src)
    target_link_libraries(cml_dispatch_test PRIVATE cml)
    set_target_properties(cml_dispatch_test PROPERTIES C_EXTENSIONS NO)
    foreach(backend IN ITEMS scalar auto avx2)
        add_test(NAME cml.dispatch.${backend} COMMAND cml_dispatch_test ${backend})
        set_tests_properties(cml.dispatch.${backend} PROPERTIES
            ENVIRONMENT "CML_BACKEND=${backend}" SKIP_RETURN_CODE 77 LABELS "kernels")
    endforeach()

endif()

if(CML_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
