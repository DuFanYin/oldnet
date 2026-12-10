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
target_link_libraries(swarm-check swarm-model)

add_executable(dump-ref model/check/dump_ref.cpp)
target_link_libraries(dump-ref llama ggml ggml-base ggml-cpu)

# swarm/: the distributed system, using the model only through Model, State, Runner and Exchange
set(SWARM_NET swarm/plan.cpp swarm/control/view.cpp swarm/net/net.cpp swarm/net/trace.cpp)

add_executable(swarm-node swarm/node/main.cpp ${SWARM_NET} swarm/node/shared.cpp swarm/node/node.cpp
               swarm/node/steps.cpp swarm/node/sync.cpp swarm/node/owner.cpp swarm/control/membership.cpp
               swarm/control/failover.cpp swarm/control/repair.cpp)
target_link_libraries(swarm-node swarm-model pthread)

# the client: no ggml
# swarm/core/: the protocol core (the design notes): every rule, no I/O, no clock, no model
add_library(swarm-core STATIC swarm/core/layout.cpp swarm/core/view.cpp swarm/core/core.cpp swarm/core/data.cpp
            swarm/core/seqs.cpp swarm/core/sync.cpp swarm/core/owner.cpp swarm/core/prober.cpp swarm/core/spread.cpp
            swarm/core/roles.cpp swarm/core/look.cpp swarm/core/pull.cpp swarm/core/claim.cpp swarm/core/repair.cpp swarm/core/client.cpp)

# swarm/drill/: the protocol cores of a run in one process, a made-up network, virtual time
add_executable(swarm-drill swarm/drill/main.cpp swarm/drill/world.cpp swarm/drill/net.cpp swarm/drill/fake.cpp swarm/drill/checks.cpp)
target_link_libraries(swarm-drill swarm-core)

# swarm/core2/, swarm/drill2/: the protocol core of the design notes and its drill, side by side
# with the old ones until they replace them
add_library(swarm-core2 STATIC swarm/core2/layout.cpp swarm/core2/msg.cpp swarm/core2/core.cpp swarm/core2/record.cpp
            swarm/core2/values.cpp swarm/core2/steps.cpp swarm/core2/push.cpp swarm/core2/relay.cpp swarm/core2/client.cpp
            swarm/core2/saves.cpp swarm/core2/admit.cpp)
add_executable(swarm-drill2 swarm/drill2/main.cpp swarm/drill2/world.cpp swarm/drill2/net.cpp swarm/drill2/fake.cpp swarm/drill2/checks.cpp swarm/drill2/judge.cpp)
target_link_libraries(swarm-drill2 swarm-core2)

add_executable(core-tests swarm/tests/core_tests.cpp)
target_link_libraries(core-tests swarm-core)
add_executable(core2-tests swarm/tests/core2_tests.cpp)
target_link_libraries(core2-tests swarm-core2)

add_executable(swarm-client swarm/client/client.cpp ${SWARM_NET})
target_link_libraries(swarm-client pthread)
