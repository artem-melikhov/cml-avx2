foreach(model IN ITEMS linear_regression logistic_regression kmeans)
    add_executable(cml_example_${model} ${model}.c)
    target_link_libraries(cml_example_${model} PRIVATE cml::cml)
    set_target_properties(cml_example_${model} PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
    if(BUILD_TESTING)
        add_test(NAME cml.example.${model} COMMAND cml_example_${model})
        set_tests_properties(cml.example.${model} PROPERTIES LABELS "examples")
    endif()
endforeach()

if(CML_USE_LBFGS)
    target_compile_definitions(cml_example_logistic_regression PRIVATE CML_USE_LBFGS)
endif()
