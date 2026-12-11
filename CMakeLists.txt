# The C++: Qwen4-35B-A3B over many small nodes, CPU only (docs/system.md).
# Built inside the container against the ggml that third_party/llama.cpp builds:
#   cmake -S . -B build && cmake --build build -j
cmake_minimum_required(VERSION 3.20)
project(OldNet CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
set(LLAMA_BIN ${LLAMA}/build/bin)

# A restrained subset of C++: no exceptions, errors end the process.
add_compile_options(-march=native -Wall -Wextra -fno-exceptions)
# -DSANITIZE=ON: AddressSanitizer and UndefinedBehaviorSanitizer (a build directory of its own)
option(SANITIZE "build with ASan and UBSan" OFF)
if(SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

# includes are written from the repository's root: "model/runner.h", "protocol/wire.h"
include_directories(${LLAMA}/ggml/include ${LLAMA}/include ${CMAKE_CURRENT_SOURCE_DIR})
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})

# model/: the model on one node (a node's share, one step); it knows nothing of networks
add_library(model STATIC model/gguf_model.cpp model/weights.cpp model/model.cpp model/tables.cpp model/graph.cpp
            model/runner.cpp model/pad.cpp)
target_link_libraries(model ggml ggml-base ggml-cpu)

add_executable(model-info model/info.cpp)
target_link_libraries(model-info model)

# model/check/: the model against llama.cpp's reference outputs, and dump-ref, which makes them
add_executable(model-check model/check/main.cpp model/check/check.cpp)
target_link_libraries(model-check model protocol)

add_executable(dump-ref model/check/dump_ref.cpp)
target_link_libraries(dump-ref llama ggml ggml-base ggml-cpu)

# pad-bench: one shard's steps with the CPU padded spun or slept (the design notes)
add_executable(pad-bench model/check/pad_bench.cpp)
target_link_libraries(pad-bench model)

# protocol/: the distributed system's rules, using the model only through Model, State, Runner and Exchange
add_library(protocol STATIC protocol/layout.cpp protocol/msg.cpp protocol/node.cpp protocol/record.cpp
            protocol/values.cpp protocol/steps.cpp protocol/push.cpp protocol/pieces.cpp protocol/relay.cpp protocol/client.cpp
            protocol/checkpoints.cpp protocol/admit.cpp protocol/directory.cpp)

# simulation/: the protocol in one process, with a made-up network and compute and virtual time
add_executable(simulate simulation/main.cpp simulation/options.cpp simulation/faults.cpp simulation/run.cpp
               simulation/suite.cpp simulation/random.cpp simulation/world.cpp simulation/fake_net.cpp
               simulation/fake_compute.cpp simulation/invariants.cpp simulation/judge.cpp simulation/net_check.cpp)
target_link_libraries(simulate protocol)

add_executable(protocol-tests tests/protocol_tests.cpp)
target_link_libraries(protocol-tests protocol)
enable_testing()	# ctest: the unit tests, and the simulation's scenarios (a few minutes)
add_test(NAME protocol-tests COMMAND protocol-tests)
add_test(NAME simulation-suite COMMAND simulate --suite)
add_test(NAME simulation-net COMMAND simulate --check-net)

# runtime/: the protocol on real nodes and clients (processes, sockets, the model)
add_library(runtime STATIC runtime/net.cpp runtime/log.cpp runtime/loop.cpp runtime/process.cpp runtime/plan.cpp
            runtime/endpoint.cpp runtime/fetch.cpp runtime/store.cpp runtime/shard.cpp runtime/compute.cpp)
target_link_libraries(runtime protocol model pthread)
add_executable(runtime-tests tests/runtime_tests.cpp)
target_link_libraries(runtime-tests runtime)
add_test(NAME runtime-tests COMMAND runtime-tests)
add_executable(compute-node runtime/node.cpp)
target_link_libraries(compute-node runtime protocol model pthread)
add_executable(client runtime/client.cpp)
target_link_libraries(client runtime protocol model pthread)
