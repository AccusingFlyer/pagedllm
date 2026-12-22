cmake_minimum_required(VERSION 3.18)
project(pagedllm LANGUAGES CXX)

option(PAGEDLLM_CUDA "Build the CUDA backend" OFF)
option(PAGEDLLM_EMULATE "Run the CUDA kernels on the CPU through tests/emu, for testing without a GPU" OFF)
option(PAGEDLLM_ASAN "Build with AddressSanitizer" OFF)
if(PAGEDLLM_CUDA AND PAGEDLLM_EMULATE)
  message(FATAL_ERROR "Choose one of PAGEDLLM_CUDA and PAGEDLLM_EMULATE")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()
if(PAGEDLLM_ASAN)
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
endif()

# CPU reference backend. Every CUDA kernel is tested against it.
add_library(pagedllm_cpu src/block_manager.cpp src/config.cpp src/cpu_model.cpp src/cpu_ops.cpp
                         src/json.cpp src/quantize.cpp src/safetensors.cpp src/scheduler.cpp)
target_include_directories(pagedllm_cpu PUBLIC include)
target_compile_options(pagedllm_cpu PRIVATE -Wall -Wextra)
find_package(OpenMP COMPONENTS CXX)  # optional: spreads the CPU math over all cores
if(OpenMP_CXX_FOUND)
  target_link_libraries(pagedllm_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(pagedllm src/main.cpp)
target_link_libraries(pagedllm PRIVATE pagedllm_cpu)

foreach(name cpu_ops loader reference scheduler)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE pagedllm_cpu)
  target_compile_options(test_${name} PRIVATE -Wall -Wextra)
endforeach()
add_test(NAME cpu_ops COMMAND test_cpu_ops)
add_test(NAME loader COMMAND test_loader)
add_test(NAME scheduler COMMAND test_scheduler)
# Tiny random models checked against Hugging Face output (tools/make_reference.py).
foreach(kind tied untied)
  set(dir ${CMAKE_SOURCE_DIR}/tests/data/tiny_qwen2/${kind})
  add_test(NAME reference_${kind} COMMAND test_reference cpu ${dir} ${dir}/reference.safetensors 5e-5)
endforeach()
set_tests_properties(cpu_ops loader scheduler reference_tied reference_untied PROPERTIES LABELS cpu)

set(CUDA_SOURCES kernels/attention.cu kernels/elementwise.cu kernels/linear.cu
                 kernels/linear_int4.cu kernels/sample.cu src/cuda_model.cu)
if(PAGEDLLM_CUDA)
  # sm_75 = Turing (Tesla T4), the GPU all results are measured on.
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_library(pagedllm_cuda ${CUDA_SOURCES})

  add_executable(bench_bandwidth bench/bench_bandwidth.cu)
  target_link_libraries(bench_bandwidth PRIVATE pagedllm_cuda)
elseif(PAGEDLLM_EMULATE)
  # Compile the same .cu files as plain C++ against the stand-in CUDA headers.
  set_source_files_properties(${CUDA_SOURCES} tests/test_cuda_ops.cu PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "-xc++;-fno-strict-aliasing;-Wno-unknown-pragmas")
  add_library(pagedllm_cuda ${CUDA_SOURCES} tests/emu/emu.cpp)
  target_include_directories(pagedllm_cuda BEFORE PUBLIC tests/emu)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(pagedllm_cuda PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

if(TARGET pagedllm_cuda)
  target_link_libraries(pagedllm_cuda PUBLIC pagedllm_cpu)
  target_link_libraries(test_reference PRIVATE pagedllm_cuda)
  target_compile_definitions(test_reference PRIVATE PAGEDLLM_HAS_CUDA)

  add_executable(test_cuda_ops tests/test_cuda_ops.cu)
  target_link_libraries(test_cuda_ops PRIVATE pagedllm_cuda)
  add_test(NAME cuda_ops COMMAND test_cuda_ops)
  add_executable(test_engine tests/test_engine.cpp)
  target_link_libraries(test_engine PRIVATE pagedllm_cuda)
  add_test(NAME engine COMMAND test_engine ${CMAKE_SOURCE_DIR}/tests/data/tiny_qwen2/tied)
  set(cuda_tests cuda_ops engine)
  foreach(kind tied untied)
    set(dir ${CMAKE_SOURCE_DIR}/tests/data/tiny_qwen2/${kind})
    add_test(NAME cuda_reference_${kind}
             COMMAND test_reference cuda ${dir} ${dir}/reference.safetensors 2e-2)
    list(APPEND cuda_tests cuda_reference_${kind})
  endforeach()
  # Exit code 77 = no GPU here. Set PAGEDLLM_REQUIRE_GPU=1 to make that a failure.
  set_tests_properties(${cuda_tests} PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
endif()
