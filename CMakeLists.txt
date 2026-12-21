cmake_minimum_required(VERSION 3.18)
project(pagedllm LANGUAGES CXX)

option(PAGEDLLM_CUDA "Build the CUDA backend" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

# CPU reference backend. Every CUDA kernel is tested against it.
add_library(pagedllm_cpu src/config.cpp src/cpu_model.cpp src/cpu_ops.cpp src/json.cpp
                         src/safetensors.cpp)
target_include_directories(pagedllm_cpu PUBLIC include)
target_compile_options(pagedllm_cpu PRIVATE -Wall -Wextra)
find_package(OpenMP COMPONENTS CXX)  # optional: spreads the CPU math over all cores
if(OpenMP_CXX_FOUND)
  target_link_libraries(pagedllm_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(pagedllm src/main.cpp)
target_link_libraries(pagedllm PRIVATE pagedllm_cpu)

foreach(name cpu_ops loader reference)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE pagedllm_cpu)
  target_compile_options(test_${name} PRIVATE -Wall -Wextra)
endforeach()
add_test(NAME cpu_ops COMMAND test_cpu_ops)
add_test(NAME loader COMMAND test_loader)
# Tiny random models checked against Hugging Face output (tools/make_reference.py).
foreach(kind tied untied)
  set(dir ${CMAKE_SOURCE_DIR}/tests/data/tiny_qwen2/${kind})
  add_test(NAME reference_${kind} COMMAND test_reference ${dir} ${dir}/reference.safetensors 5e-5)
endforeach()
set_tests_properties(cpu_ops loader reference_tied reference_untied PROPERTIES LABELS cpu)

if(PAGEDLLM_CUDA)
  # sm_75 = Turing (Tesla T4), the GPU all results are measured on.
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  add_library(pagedllm_cuda kernels/axpy.cu)
  target_link_libraries(pagedllm_cuda PUBLIC pagedllm_cpu)

  add_executable(test_cuda_ops tests/test_cuda_ops.cu)
  target_link_libraries(test_cuda_ops PRIVATE pagedllm_cuda)
  add_test(NAME cuda_ops COMMAND test_cuda_ops)
  # Exit code 77 = no GPU here. Set PAGEDLLM_REQUIRE_GPU=1 to make that a failure.
  set_tests_properties(cuda_ops PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)

  add_executable(bench_bandwidth bench/bench_bandwidth.cu)
  target_link_libraries(bench_bandwidth PRIVATE pagedllm_cuda)
endif()
