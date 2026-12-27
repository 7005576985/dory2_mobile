cmake_minimum_required(VERSION 3.22.1)
project(dory_bridge LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Android 16 (API 35+) 16KB ELF page-size compliance for all shared libraries
add_link_options(-Wl,-z,max-page-size=16384)

# Build llama.cpp and ggml as shared libraries for arm64-v8a
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(GGML_OPENMP ON CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory(
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp
)

add_library(dory_bridge SHARED dory_bridge.cpp)

target_include_directories(dory_bridge PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp/ggml/include
)

target_compile_options(dory_bridge PRIVATE
    -O3
    -fvisibility=hidden
    -Wall
    -Wextra
)

target_link_options(dory_bridge PRIVATE
    -Wl,-z,max-page-size=16384
)

target_link_libraries(dory_bridge PRIVATE
    llama
    ggml
    log
)
