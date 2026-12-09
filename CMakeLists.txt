
cmake_minimum_required(VERSION 3.24)

project(MetalFlashAttention
    VERSION 0.1.0
    LANGUAGES CXX OBJCXX
)

if(NOT APPLE)
    message(FATAL_ERROR "MetalFlashAttention requires macOS.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

find_library(METAL_FRAMEWORK Metal REQUIRED)
find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)

# Core library
add_library(flash_attention
    src/attention.mm
    src/metal_context.mm
    src/tensor.cpp
    src/benchmark.cpp
)

target_include_directories(flash_attention
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(flash_attention
    PUBLIC
        ${METAL_FRAMEWORK}
        ${FOUNDATION_FRAMEWORK}
)

target_compile_options(flash_attention PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O3>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>
)

target_compile_definitions(flash_attention PRIVATE
    FA_SHADER_PATH="${PROJECT_SOURCE_DIR}/shaders/flash_attention.metal"
)

# Demo
add_executable(flash_attention_demo
    src/main.cpp
    tests/reference_attention.cpp
)

target_link_libraries(flash_attention_demo
    PRIVATE flash_attention
)

# Correctness tests
add_executable(flash_attention_correctness
    tests/reference_attention.cpp
    tests/test_correctness.cpp
)

target_link_libraries(flash_attention_correctness
    PRIVATE flash_attention
)

# Numerical tests
add_executable(flash_attention_numerics
    tests/reference_attention.cpp
    tests/test_numerics.cpp
)

target_link_libraries(flash_attention_numerics
    PRIVATE flash_attention
)

# Benchmark
add_executable(flash_attention_bench
    benchmarks/benchmark_suite.cpp
)

target_link_libraries(flash_attention_bench
    PRIVATE flash_attention
)

# Test include directories
foreach(target
    flash_attention_demo
    flash_attention_correctness
    flash_attention_numerics
)
    target_include_directories(${target} PRIVATE
        ${PROJECT_SOURCE_DIR}/tests
    )
endforeach()

# CTest
enable_testing()

add_test(
    NAME correctness
    COMMAND flash_attention_correctness
)

add_test(
    NAME numerics
    COMMAND flash_attention_numerics
)
