# The C++: Qwen4-35B-A3B over many small nodes, CPU only (docs/system.md).
# Built inside the container against the ggml that third_party/llama.cpp builds:
#   cmake -S . -B build && cmake --build build -j
# This file holds what every part shares; each part's directory lists its own sources, programs and unit tests and
# what it uses, in its CMakeLists.txt, and passes what it uses on to what uses it (PUBLIC). layout/ and device/ have
# no library of their own: their files are at the levels of the parts they serve (tests/layers.py), and each joins the
# library of its level.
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

# includes are written from the repository's root: "base/util.h", "model/run/runner.h", "protocol/wire.h"
include_directories(${LLAMA}/ggml/include ${LLAMA}/include ${CMAKE_CURRENT_SOURCE_DIR})
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})
# every program in build/ itself, whichever directory lists it: the scripts find them there (emulator's BUILD)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

enable_testing()	# ctest: the unit tests (tests/CMakeLists.txt), and the simulation's scenarios (simulator/CMakeLists.txt)

# base/: headers only (fatal errors, formatted strings, clocks), for every part; nothing to build. The parts, each
# after what it uses, and layout/ and device/ after the libraries their files join:
add_subdirectory(model)		# the model on one node
add_subdirectory(protocol)	# the distributed system's rules
add_subdirectory(simulator)	# the protocol in one process
add_subdirectory(runtime)	# the protocol on real nodes and clients
add_subdirectory(layout)	# how the model is cut across the nodes, and what each node holds: model-info
add_subdirectory(device)	# the small computer a node stands for, and its time charged: pad-bench
add_subdirectory(experiments)	# the model against llama.cpp: model-check, dump-ref
add_subdirectory(emulator)	# the emulator's programs in C
add_subdirectory(tests)		# the unit tests of every part, apart from the code they test
