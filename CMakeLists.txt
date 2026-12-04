cmake_minimum_required(VERSION 3.20)
project(tensor_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unknown-pragmas)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
endif()

find_package(OpenMP)

# ---- CPU inference engine ----
add_library(engine_core
  src/safetensors.cpp
  src/ops.cpp
  src/model.cpp
  src/generate.cpp
)
target_include_directories(engine_core PUBLIC include)
if(OpenMP_CXX_FOUND)
  target_link_libraries(engine_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(run_model src/main.cpp)
target_link_libraries(run_model PRIVATE engine_core)

# ---- tests ----
enable_testing()
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE engine_core)
add_test(NAME test_engine COMMAND test_engine WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# ---- CUDA kernels (optional; built only when nvcc is available) ----
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  add_library(engine_cuda kernels/ops.cu)
  target_include_directories(engine_cuda PUBLIC kernels)
  message(STATUS "CUDA found: building engine_cuda kernels")
else()
  message(STATUS "CUDA not found: building CPU engine only")
endif()
