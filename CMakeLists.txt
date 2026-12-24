cmake_minimum_required(VERSION 3.20)
project(cml VERSION 0.1.0 LANGUAGES C)

include(CTest)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CML_BUILD_EXAMPLES "Build the CML examples" OFF)
option(CML_BUILD_BENCHMARKS "Build the CML benchmarks" OFF)
option(CML_USE_LBFGS "Use L-BFGS for logistic regression in examples and benchmarks" OFF)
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
target_include_directories(cml PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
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
    add_executable(cml_link_test tests/link_test.c)
    target_link_libraries(cml_link_test PRIVATE cml)
    set_target_properties(cml_link_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.link COMMAND cml_link_test "${PROJECT_VERSION}")

    add_executable(cml_data_test tests/data_test.c)
    target_link_libraries(cml_data_test PRIVATE cml)
    set_target_properties(cml_data_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.data COMMAND cml_data_test)

    add_executable(cml_linalg_test tests/linalg_test.c)
    target_include_directories(cml_linalg_test PRIVATE src)
    target_link_libraries(cml_linalg_test PRIVATE cml)
    set_target_properties(cml_linalg_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.linalg COMMAND cml_linalg_test)

    add_executable(cml_linear_regression_test tests/linear_regression_test.c)
    target_link_libraries(cml_linear_regression_test PRIVATE cml)
    set_target_properties(cml_linear_regression_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.linear_regression COMMAND cml_linear_regression_test)

    add_executable(cml_logistic_regression_test tests/logistic_regression_test.c)
    target_link_libraries(cml_logistic_regression_test PRIVATE cml)
    set_target_properties(cml_logistic_regression_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.logistic_regression COMMAND cml_logistic_regression_test)

    add_executable(cml_kmeans_test tests/kmeans_test.c)
    target_link_libraries(cml_kmeans_test PRIVATE cml)
    set_target_properties(cml_kmeans_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.kmeans COMMAND cml_kmeans_test)

    add_executable(cml_dispatch_test tests/dispatch_test.c)
    target_include_directories(cml_dispatch_test PRIVATE src)
    target_link_libraries(cml_dispatch_test PRIVATE cml)
    set_target_properties(cml_dispatch_test PROPERTIES C_EXTENSIONS NO)
    foreach(backend IN ITEMS scalar auto avx2)
        add_test(NAME cml.dispatch.${backend} COMMAND cml_dispatch_test ${backend})
        set_tests_properties(cml.dispatch.${backend} PROPERTIES
            ENVIRONMENT "CML_BACKEND=${backend}" SKIP_RETURN_CODE 77 LABELS "kernels")
    endforeach()

    add_executable(cml_models_comparison_test tests/models_comparison_test.c)
    target_include_directories(cml_models_comparison_test PRIVATE src)
    target_link_libraries(cml_models_comparison_test PRIVATE cml)
    set_target_properties(cml_models_comparison_test PROPERTIES C_EXTENSIONS NO)
    add_test(NAME cml.models.scalar COMMAND cml_models_comparison_test scalar)
    add_test(NAME cml.models.compare COMMAND cml_models_comparison_test compare)
    set_tests_properties(cml.models.scalar cml.models.compare PROPERTIES
        LABELS "api;numerical" SKIP_RETURN_CODE 77)

    if(UNIX)
        add_executable(cml_guard_pages_test tests/guard_pages_test.c)
        target_include_directories(cml_guard_pages_test PRIVATE src)
        target_link_libraries(cml_guard_pages_test PRIVATE cml)
        set_target_properties(cml_guard_pages_test PROPERTIES C_EXTENSIONS NO)
        foreach(backend IN ITEMS scalar avx2)
            add_test(NAME cml.guard_pages.${backend} COMMAND cml_guard_pages_test ${backend})
            set_tests_properties(cml.guard_pages.${backend} PROPERTIES
                ENVIRONMENT "CML_BACKEND=${backend}" SKIP_RETURN_CODE 77
                LABELS "kernels;memory")
        endforeach()
    endif()

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_ID MATCHES "^(Clang|GNU)$")
        add_executable(cml_allocation_failure_test tests/allocation_failure_test.c)
        target_link_libraries(cml_allocation_failure_test PRIVATE cml)
        target_link_options(cml_allocation_failure_test PRIVATE
            "-Wl,--wrap=malloc" "-Wl,--wrap=calloc")
        set_target_properties(cml_allocation_failure_test PROPERTIES C_EXTENSIONS NO)
        add_test(NAME cml.allocation_failure COMMAND cml_allocation_failure_test)
        set_tests_properties(cml.allocation_failure PROPERTIES LABELS "api;memory")
    endif()

    option(CML_TEST_EMULATED_CPU "Test the AVX2 binary with QEMU CPUs lacking AVX2" OFF)
    if(CML_TEST_EMULATED_CPU)
        if(NOT cml_have_avx2)
            message(FATAL_ERROR "CML_TEST_EMULATED_CPU requires the AVX2 assembly build")
        endif()
        find_program(CML_QEMU_X86_64 qemu-x86_64 REQUIRED)
        foreach(cpu IN ITEMS SandyBridge Nehalem)
            foreach(backend IN ITEMS auto avx2)
                add_test(NAME cml.fallback.${cpu}.${backend}
                    COMMAND "${CML_QEMU_X86_64}" -cpu ${cpu}
                        $<TARGET_FILE:cml_dispatch_test> no-avx2)
                set_tests_properties(cml.fallback.${cpu}.${backend} PROPERTIES
                    ENVIRONMENT "CML_BACKEND=${backend}" LABELS "kernels;fallback")
            endforeach()
        endforeach()
        add_test(NAME cml.models.no_avx2 COMMAND "${CML_QEMU_X86_64}" -cpu SandyBridge
            $<TARGET_FILE:cml_models_comparison_test> scalar)
        set_tests_properties(cml.models.no_avx2 PROPERTIES
            ENVIRONMENT "CML_BACKEND=avx2" LABELS "api;fallback")
    endif()

    set_tests_properties(cml.link cml.data cml.linalg PROPERTIES LABELS "unit")
    set_tests_properties(cml.linear_regression cml.logistic_regression cml.kmeans
        PROPERTIES LABELS "api")
endif()

if(CML_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(CML_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
    add_subdirectory(benchmarks)
endif()

set(cml_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cml")
configure_package_config_file(cmake/cmlConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/cmlConfig.cmake"
    INSTALL_DESTINATION "${cml_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cmlConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion)
install(TARGETS cml EXPORT cmlTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/cml DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT cmlTargets FILE cmlTargets.cmake NAMESPACE cml::
    DESTINATION "${cml_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cmlConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/cmlConfigVersion.cmake"
    DESTINATION "${cml_package_dir}")
