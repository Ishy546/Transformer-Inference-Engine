cmake_minimum_required(VERSION 3.20)
project(tensor_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

add_library(engine_core
  src/tensor.cpp
  src/forward.cpp
)
target_include_directories(engine_core PUBLIC include)

if(CMAKE_CUDA_COMPILER)
  target_sources(engine_core PRIVATE kernels/ops.cu)
  target_compile_definitions(engine_core PUBLIC USE_CUDA=1)
endif()

add_executable(run_model src/main.cpp)
target_link_libraries(run_model PRIVATE engine_core)