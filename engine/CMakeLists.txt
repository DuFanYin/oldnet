# swarm engine: Qwen4-35B-A3B over many small nodes, CPU only.
# Built inside the swarm container against the ggml that third_party/llama.cpp builds:
#   cmake -S engine -B engine/build && cmake --build engine/build -j
cmake_minimum_required(VERSION 3.20)
project(swarm_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp)
set(LLAMA_BIN ${LLAMA}/build/bin)

# A restrained subset of C++: no exceptions, errors end the process.
add_compile_options(-march=native -Wall -Wextra -fno-exceptions)

include_directories(${LLAMA}/ggml/include ${LLAMA}/include)
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})

# One node of a run, and the engine's checks against llama.cpp
add_executable(swarm-node src/main.cpp src/plan.cpp src/view.cpp src/node.cpp src/failover.cpp src/vote.cpp src/net.cpp
               src/gguf_model.cpp src/weights.cpp src/model.cpp src/graph.cpp src/runner.cpp src/pad.cpp
               src/check.cpp)
target_link_libraries(swarm-node ggml ggml-base ggml-cpu pthread)

# The client of a pipeline: no ggml
add_executable(swarm-client src/client.cpp src/net.cpp src/view.cpp src/plan.cpp)
target_link_libraries(swarm-client pthread)

# Reference outputs from llama.cpp, to check the engine against
add_executable(dump-ref tools/dump_ref.cpp)
target_link_libraries(dump-ref llama ggml ggml-base ggml-cpu)
