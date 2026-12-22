cmake_minimum_required(VERSION 3.24)
project(ov_dsl_runtime_poc LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(session.cmake)
ov_add_dsl_session()

add_executable(dsl_session_test session_test.cpp)
target_link_libraries(dsl_session_test PRIVATE npu_dsl_session)

enable_testing()
add_test(NAME dsl_session_device
    COMMAND dsl_session_test "${DSL_PACKAGE}/weights" "${CMAKE_CURRENT_BINARY_DIR}/session_traces")
set_tests_properties(dsl_session_device PROPERTIES LABELS "NPU;DSL;DEVICE" TIMEOUT 180)