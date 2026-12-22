function(ov_add_dsl_session)
    if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
        message(FATAL_ERROR "The DSL runtime PoC currently requires 64-bit Windows")
    endif()
    foreach(required GENERIC_COMPUTE_ROOT MV_TOOLS_PATH DSL_ROOT GGML_ROOT
                     DSL_PACKAGE DSL_ELF DSL_ELF_SHA256 DSL_METADATA_SHA256)
        if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
            message(FATAL_ERROR "Set ${required} explicitly")
        endif()
    endforeach()
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../check_package.py"
                --package "${DSL_PACKAGE}" --metadata-sha256 "${DSL_METADATA_SHA256}"
        COMMAND_ERROR_IS_FATAL ANY
    )
    file(SHA256 "${DSL_ELF}" actual_elf_sha256)
    if(NOT actual_elf_sha256 STREQUAL DSL_ELF_SHA256)
        message(FATAL_ERROR "DSL ELF SHA-256 mismatch")
    endif()
    set(BUILD_SHARED_LIBS OFF)
    set(binary_dir "${CMAKE_CURRENT_BINARY_DIR}/dsl_session")
    configure_file("${DSL_ELF}" "${binary_dir}/npu5010_qwen3_model.elf" COPYONLY)
    add_custom_command(
        OUTPUT "${binary_dir}/generated_kernels_registry.cpp"
        COMMAND "${CMAKE_COMMAND}" "-DKERNELS_FOLDER:PATH=${binary_dir}"
                "-DGENERATED_FILEPATH:FILEPATH=${binary_dir}/generated_kernels_registry.cpp"
                -P "${GENERIC_COMPUTE_ROOT}/scripts/generate_kernels_registry.cmake"
        DEPENDS "${binary_dir}/npu5010_qwen3_model.elf"
        VERBATIM
    )
    add_library(generated_kernels_registry STATIC "${binary_dir}/generated_kernels_registry.cpp")
    add_subdirectory("${GENERIC_COMPUTE_ROOT}" "${binary_dir}/generic_compute" EXCLUDE_FROM_ALL)
    set(GGML_CPU OFF)
    set(GGML_BUILD_TESTS OFF)
    set(GGML_BUILD_EXAMPLES OFF)
    add_subdirectory("${GGML_ROOT}" "${binary_dir}/ggml" EXCLUDE_FROM_ALL)
    add_library(npu_dsl_session STATIC "${DSL_ROOT}/kernels_poc/qwen3_llama/npu_session.cpp")
    target_include_directories(npu_dsl_session
        PUBLIC "${DSL_ROOT}/kernels_poc/qwen3_llama"
        PRIVATE "${DSL_PACKAGE}/generated")
    target_link_libraries(npu_dsl_session PRIVATE npu_runtime ggml-base)
    target_compile_features(npu_dsl_session PUBLIC cxx_std_17)
    if(MSVC)
        target_compile_options(npu_dsl_session PRIVATE /utf-8 /bigobj)
    endif()
endfunction()