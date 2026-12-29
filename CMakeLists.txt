# The C++: Qwen4-35B-A3B over many small nodes, CPU only.
# Built inside the container against the ggml that third_party/llama.cpp builds:
#   cmake -S . -B build && cmake --build build -j
# This file holds what every part shares; each part's directory lists its own sources, programs and unit tests and
# what it uses, in its CMakeLists.txt, and passes what it uses on to what uses it (PUBLIC).
cmake_minimum_required(VERSION 3.20)
project(OldNet C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LLAMA ${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp)
set(LLAMA_BIN ${LLAMA}/build/bin)

# An error that ends the process is thrown as a standard exception where it is found and caught only in main. One that
# is thrown on another thread is caught nowhere: the process ends at once (std::terminate), as a node that is killed.
add_compile_options(-march=native -Wall -Wextra)
# Besides, the warnings that all the C++ holds to, whichever part it is in.
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wcast-qual;-Wcast-align;-Woverloaded-virtual;-Wformat=2;-Wimplicit-fallthrough;-Wredundant-decls;-Wextra-semi;-Wzero-as-null-pointer-constant;-Wsuggest-override;-Wduplicated-cond;-Wduplicated-branches;-Wundef;-Wunused-macros>")
# What a part adds for its own files once they hold to it (its CMakeLists.txt; tests/CMakeLists.txt for its tests), until
# every part does and it is on here: a conversion that may change a value is written, as a C++ cast, and none is written
# where there is nothing to convert; no local name hides another. A file that includes a header of a part that does
# not hold to it yet waits for that part.
set(PART_WARNINGS -Wold-style-cast -Wconversion -Wsign-conversion -Wshadow=local -Wswitch-enum -Wuseless-cast
    -Wdouble-promotion -Wlogical-op -Wnon-virtual-dtor -Wmissing-declarations)
# For a file of a part that holds to them which waits for another part: the same, off.
list(TRANSFORM PART_WARNINGS REPLACE "^-W" "-Wno-" OUTPUT_VARIABLE NO_PART_WARNINGS)
# -DSANITIZE=ON: AddressSanitizer and UndefinedBehaviorSanitizer (a build directory of its own)
option(SANITIZE "build with ASan and UBSan" OFF)
if(SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

# includes are written from the repository's root: "device/clock.h", "model/run/runner.h", "protocol/transport/datagram.h"
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
# ggml's and llama.cpp's headers are another project's: the warnings are for this one's code
include_directories(SYSTEM ${LLAMA}/ggml/include ${LLAMA}/include)
link_directories(${LLAMA_BIN})
set(CMAKE_BUILD_RPATH ${LLAMA_BIN})
# every program in build/ itself, whichever directory lists it: the scripts find them there (emulator's BUILD)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

enable_testing()	# ctest: the unit tests (tests/CMakeLists.txt), and the simulation's scenarios (simulator/CMakeLists.txt)

# common/ is headers alone, for every part. The parts, each after what it uses:
add_subdirectory(device)	# the small computer that a node stands for
add_subdirectory(model)		# the model on one node
add_subdirectory(protocol)	# the distributed system's rules
add_subdirectory(formulas)	# the mathematical model's program: survival-odds
add_subdirectory(planning)	# a deployment's plan: how the layers are divided, what a node's memory holds
add_subdirectory(simulator)	# the protocol in one process
add_subdirectory(runtime)	# the protocol on real nodes; model-info
add_subdirectory(experiments)	# the model against llama.cpp, and the instruments: model-check, dump-ref, calibrate, pad-bench
add_subdirectory(emulator)	# the emulator's programs in C
add_subdirectory(tests)		# the unit tests of every part, apart from the code they test
