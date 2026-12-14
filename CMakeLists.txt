# The C++: Qwen4-35B-A3B over many small nodes, CPU only (docs/system.md).
# Built inside the container against the ggml that third_party/llama.cpp builds:
#   cmake -S . -B build && cmake --build build -j
cmake_minimum_required(VERSION 3.20)
project(OldNet C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
set(LLAMA_BIN ${LLAMA}/build/bin)

# A restrained subset of C++: no exceptions, errors end the process.
add_compile_options(-march=native -Wall -Wextra $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
# -DSANITIZE=ON: AddressSanitizer and UndefinedBehaviorSanitizer (a build directory of its own)
option(SANITIZE "build with ASan and UBSan" OFF)
if(SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

# includes are written from the repository's root: "base/util.h", "model/runner.h", "protocol/wire.h"
include_directories(${LLAMA}/ggml/include ${LLAMA}/include ${CMAKE_CURRENT_SOURCE_DIR})
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})

# base/: headers only (fatal errors, formatted strings, clocks), for every part; nothing to build

# model/: the model on one node (a node's share, one step); it knows nothing of networks
add_library(model STATIC model/gguf_model.cpp model/weights.cpp model/model.cpp model/budget.cpp model/tables.cpp
            model/graph.cpp model/graph_cache.cpp model/runner.cpp model/pad.cpp model/graph_sizes.cpp)
target_link_libraries(model ggml ggml-base ggml-cpu)

# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock
add_library(protocol STATIC protocol/settings.cpp protocol/layout.cpp protocol/request_steps.cpp protocol/msg.cpp
            protocol/node.cpp protocol/record.cpp protocol/values.cpp protocol/steps.cpp protocol/push.cpp protocol/pieces.cpp
            protocol/relay.cpp protocol/client.cpp protocol/checkpoints.cpp protocol/admit.cpp protocol/directory.cpp
            protocol/link.cpp)

# simulator/: the protocol in one process, with a made-up network and compute and virtual time
add_executable(simulate simulator/main.cpp simulator/options.cpp simulator/faults.cpp simulator/run.cpp
               simulator/suite.cpp simulator/random.cpp simulator/simulation.cpp simulator/fake_net.cpp
               simulator/fake_compute.cpp simulator/invariants.cpp simulator/judge.cpp simulator/net_check.cpp
               simulator/judge_check.cpp simulator/odds.cpp)
target_link_libraries(simulate protocol)

add_executable(protocol-tests tests/protocol/main.cpp tests/protocol/layout_msg.cpp tests/protocol/directory.cpp
               tests/protocol/client.cpp tests/protocol/node.cpp tests/protocol/checkpoints.cpp tests/protocol/relay.cpp
               tests/protocol/pieces.cpp)
target_link_libraries(protocol-tests protocol)
enable_testing()	# ctest: the unit tests, and the simulation's scenarios (a few minutes)
add_test(NAME protocol-tests COMMAND protocol-tests)
add_test(NAME simulation-suite COMMAND simulate --suite)
add_test(NAME simulation-net COMMAND simulate --check-net)
add_test(NAME simulation-judge COMMAND simulate --check-judge)
# a checkpoint off its shard: node 3 fetched shard 2, made X(2, 0) there and restarted on its home shard 0 with it
# in its storage; the push to shard 2's storer is cut, so node 3 is its only holder. Once shard 2's nodes are gone,
# the client tells the node it puts there that node 3 holds it, and that node goes on from it with no
# recomputation (D2, C2: one would be found not needed by the judge, which takes from any holder too)
add_test(NAME simulation-givers COMMAND simulate --stages 3 --P 1 --replicas 2 --spares 3 --store 2 --prompt 7 --n-gen 1000
         --set checkpoint_every=1000 --set steps_kept=2000 --fault kill:5@0.5 --fault kill:8@0.5 --fault kill:4@0.5
         --fault restart:2@0.5-60 --fault restart:7@0.5-90 --fault "cut:1|3@33.005-60" --fault restart:3@120-121
         --fault kill:0@140 --fault kill:6@140 --fault kill:2@150)
# the same with a checkpoint pulled from and counted on its shard's givers only: the new node finds X(2, 0) at a
# dead end, then the empty state (the prompt's values are no longer kept), and the client recomputes from the
# start, which the judge must find needed
add_test(NAME simulation-givers-off COMMAND simulate --stages 3 --P 1 --replicas 2 --spares 3 --store 2 --prompt 7 --n-gen 1000
         --set checkpoint_every=1000 --set steps_kept=2000 --fault kill:5@0.5 --fault kill:8@0.5 --fault kill:4@0.5
         --fault restart:2@0.5-60 --fault restart:7@0.5-90 --fault "cut:1|3@33.005-60" --fault restart:3@120-121
         --fault kill:0@140 --fault kill:6@140 --fault kill:2@150
         --set holders_give=0)
# model-tests: the model's parts that need no model file (which graphs a Runner keeps, the rows a step reads)
add_executable(model-tests tests/model_tests.cpp)
target_link_libraries(model-tests model)
add_test(NAME model-tests COMMAND model-tests)

# runtime/: the protocol on real nodes and clients. Library runtime is what a client needs too (sockets, the
# log, the loop, the process, the plan, the endpoint); library node is a node's own (the compute side on the
# model, its shard, its CPU's turns, its storage, fetching shards, the tables' rows across the network). The client
# has no model and links no ggml.
add_library(runtime STATIC runtime/net.cpp runtime/log.cpp runtime/loop.cpp runtime/process.cpp runtime/plan.cpp
            runtime/endpoint.cpp)
target_link_libraries(runtime protocol pthread)
add_library(node STATIC runtime/budget.cpp runtime/compute.cpp runtime/shard.cpp runtime/turns.cpp runtime/store.cpp
            runtime/fetch.cpp runtime/rows.cpp)
target_link_libraries(node runtime protocol model pthread)
add_executable(runtime-tests tests/runtime_tests.cpp)
target_link_libraries(runtime-tests node)
add_test(NAME runtime-tests COMMAND runtime-tests)
add_executable(compute-node runtime/node.cpp)
target_link_libraries(compute-node node runtime protocol model pthread)
add_executable(client runtime/client.cpp)
target_link_libraries(client runtime protocol pthread)

# tools/: programs on top of the parts, not part of the system
# model-info: what the model holds, and a node's memory by the budget (src/analysis/layouts.py reads its --costs and
# --layouts)
add_executable(model-info tools/model_info.cpp)
target_link_libraries(model-info node runtime protocol model pthread)

# model-check: the model against llama.cpp's reference outputs, and dump-ref, which makes them; model-check
# --gen cuts a request into steps as the protocol does
add_executable(model-check tools/model_check/main.cpp tools/model_check/check.cpp)
target_link_libraries(model-check model protocol)

add_executable(dump-ref tools/dump_ref.cpp)
target_link_libraries(dump-ref llama ggml ggml-base ggml-cpu)

# pad-bench: one shard's steps with the device's time charged (model/pad.h)
add_executable(pad-bench tools/pad_bench.cpp)
target_link_libraries(pad-bench node runtime protocol model pthread)

# src/emulator/: the emulator's programs in C (the rest of it is Python). launch enters an emulated node's network
# namespace and groups and execs a program there; burn keeps a hardware thread busy beside the nodes
# (src/emulator/cgroup.py); the probes are what the emulator's checks run in the nodes (src/emulator/validate/), in
# build/probes/
add_executable(launch src/emulator/launch.c)
add_executable(burn src/emulator/burn.c)
foreach(probe matvec stream latency scheduling)
  add_executable(probe-${probe} src/emulator/validate/probes/${probe}.c)
  target_link_libraries(probe-${probe} m)
  set_target_properties(probe-${probe} PROPERTIES OUTPUT_NAME ${probe} RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/probes)
endforeach()
