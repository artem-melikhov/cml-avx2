add_executable(cml_bench_models bench_models.c)
add_executable(cml_bench_kernels bench_kernels.c)
add_executable(cml_bench_models_profile
    bench_models.c
    profile_phases.c
    ../src/linalg.c
    ../src/kmeans.c
)

target_link_libraries(cml_bench_models PRIVATE cml)
target_link_libraries(cml_bench_kernels PRIVATE cml)
target_link_libraries(cml_bench_models_profile PRIVATE cml)
target_include_directories(cml_bench_models PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(cml_bench_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_include_directories(cml_bench_models_profile PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(cml_bench_models_profile PRIVATE CML_BENCH_PHASE_PROFILE=1)
if(CML_USE_LBFGS)
    target_compile_definitions(cml_bench_models PRIVATE CML_USE_LBFGS)
    target_compile_definitions(cml_bench_models_profile PRIVATE CML_USE_LBFGS)
endif()

set_target_properties(cml_bench_models cml_bench_kernels cml_bench_models_profile
    PROPERTIES C_EXTENSIONS NO)
