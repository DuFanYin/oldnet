# swarm's C++: Qwen4-35B-A3B over many small nodes, CPU only (docs/system.md).
# Built inside the swarm container against the ggml that third_party/llama.cpp builds:
#   cmake -S . -B build && cmake --build build -j
cmake_minimum_required(VERSION 3.20)
project(swarm CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
set(LLAMA_BIN ${LLAMA}/build/bin)

# A restrained subset of C++: no exceptions, errors end the process.
add_compile_options(-march=native -Wall -Wextra -fno-exceptions)
# -DSWARM_SANITIZE=ON: AddressSanitizer and UndefinedBehaviorSanitizer (a build directory of its own)
option(SWARM_SANITIZE "build with ASan and UBSan" OFF)
if(SWARM_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

# includes are written from the repository's root: "model/runner.h", "swarm/net/wire.h"
include_directories(${LLAMA}/ggml/include ${LLAMA}/include ${CMAKE_CURRENT_SOURCE_DIR})
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})

# model/: the model on one node (a node's share, one step); it knows nothing of networks
add_library(swarm-model STATIC model/gguf_model.cpp model/weights.cpp model/model.cpp model/graph.cpp model/runner.cpp
            model/pad.cpp)
target_link_libraries(swarm-model ggml ggml-base ggml-cpu)

add_executable(model-info model/info.cpp)
target_link_libraries(model-info swarm-model)

# model/check/: the model against llama.cpp's reference outputs, and dump-ref, which makes them
add_executable(swarm-check model/check/main.cpp model/check/check.cpp)
target_link_libraries(swarm-check swarm-model swarm-core)

add_executable(dump-ref model/check/dump_ref.cpp)
target_link_libraries(dump-ref llama ggml ggml-base ggml-cpu)

# swarm/: the distributed system, using the model only through Model, State, Runner and Exchange
add_library(swarm-core STATIC swarm/core/layout.cpp swarm/core/msg.cpp swarm/core/core.cpp swarm/core/record.cpp
            swarm/core/values.cpp swarm/core/steps.cpp swarm/core/push.cpp swarm/core/relay.cpp swarm/core/client.cpp
            swarm/core/saves.cpp swarm/core/admit.cpp)
add_executable(swarm-drill swarm/drill/main.cpp swarm/drill/options.cpp swarm/drill/faults.cpp swarm/drill/run.cpp
               swarm/drill/suite.cpp swarm/drill/random.cpp swarm/drill/world.cpp swarm/drill/net.cpp swarm/drill/fake.cpp
               swarm/drill/checks.cpp swarm/drill/judge.cpp)
target_link_libraries(swarm-drill swarm-core)

add_executable(core-tests swarm/tests/core_tests.cpp)
target_link_libraries(core-tests swarm-core)
enable_testing()	# ctest: the unit tests, and the drill's scenarios (a few minutes)
add_test(NAME core-tests COMMAND core-tests)
add_test(NAME drill-suite COMMAND swarm-drill --suite)

# swarm/runtime/: the protocol core on real nodes and clients (processes, sockets, the model)
add_library(swarm-runtime STATIC swarm/net/net.cpp swarm/runtime/plan.cpp swarm/runtime/endpoint.cpp
            swarm/runtime/copy.cpp swarm/runtime/store.cpp)
target_link_libraries(swarm-runtime swarm-core swarm-model pthread)
add_executable(runtime-tests swarm/tests/runtime_tests.cpp)
target_link_libraries(runtime-tests swarm-runtime)
add_test(NAME runtime-tests COMMAND runtime-tests)
add_executable(swarm-node swarm/runtime/node.cpp swarm/runtime/compute.cpp)
target_link_libraries(swarm-node swarm-runtime swarm-core swarm-model pthread)
add_executable(swarm-client swarm/runtime/client.cpp)
target_link_libraries(swarm-client swarm-runtime swarm-core swarm-model pthread)
