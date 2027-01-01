# The C++: Qwen4-35B-A3B over many small nodes, CPU only.
#   cmake -S . -B build && cmake --build build -j
# The protocol, the planning and the simulator, with their tests, need a C++23 compiler and nothing else. The model, the
# real processes and the emulator's programs (REAL_PROCESSES) are built against the ggml that third_party/llama.cpp
# builds, on Linux. They are built when it is there, and nothing is fetched otherwise; with -DREAL_PROCESSES=ON
# llama.cpp is fetched and built first, once.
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
if(EXISTS ${LLAMA_BIN})
  set(LLAMA_IS_BUILT ON)
else()
  set(LLAMA_IS_BUILT OFF)
endif()
option(REAL_PROCESSES "the model, the real processes and the emulator's programs too (llama.cpp is fetched for them)"
       ${LLAMA_IS_BUILT})
if(REAL_PROCESSES AND NOT LLAMA_IS_BUILT)
  # the commit the model was checked against, bit for bit (experiments/llama/)
  set(LLAMA_COMMIT dd3417bdc5072487e8d3b2e2e631de29eefd3c23)
  if(NOT EXISTS ${LLAMA}/CMakeLists.txt)
    message(STATUS "OldNet: fetching llama.cpp ${LLAMA_COMMIT} into ${LLAMA}")
    execute_process(COMMAND git clone https://github.com/ggml-org/llama.cpp ${LLAMA} COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND git -C ${LLAMA} checkout --detach ${LLAMA_COMMIT} COMMAND_ERROR_IS_FATAL ANY)
  endif()
  message(STATUS "OldNet: building llama.cpp in ${LLAMA}/build")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S ${LLAMA} -B ${LLAMA}/build -DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON -DLLAMA_CURL=OFF
            -DLLAMA_BUILD_TESTS=OFF
    COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND ${CMAKE_COMMAND} --build ${LLAMA}/build --parallel COMMAND_ERROR_IS_FATAL ANY)
endif()
if(REAL_PROCESSES)
  message(STATUS "OldNet: the protocol, the simulator, the model, the real processes and the emulator's programs")
else()
  message(STATUS "OldNet: the protocol and the simulator (no model, no real processes: -DREAL_PROCESSES=ON for them)")
endif()

# An error that ends the process is thrown as a standard exception where it is found and caught only in main. One that
# is thrown on another thread is caught nowhere: the process ends at once (std::terminate), as a node that is killed.
add_compile_options(-march=native -Wall -Wextra)
# Besides, the warnings that all the C++ holds to, whichever part it is in. Among them: a conversion that may change a
# value is written, as a C++ cast, and none is written where there is nothing to convert; no name hides another.
set(CXX_WARNINGS
    -Wcast-qual
    -Wcast-align
    -Woverloaded-virtual
    -Wformat=2
    -Wimplicit-fallthrough
    -Wredundant-decls
    -Wextra-semi
    -Wzero-as-null-pointer-constant
    -Wsuggest-override
    -Wduplicated-cond
    -Wduplicated-branches
    -Wundef
    -Wunused-macros
    -Wold-style-cast
    -Wconversion
    -Wsign-conversion
    -Wshadow
    -Wswitch-enum
    -Wuseless-cast
    -Wdouble-promotion
    -Wlogical-op
    -Wnon-virtual-dtor
    -Wmissing-declarations)
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # (GCC's own, which another compiler does not know)
  list(REMOVE_ITEM CXX_WARNINGS -Wduplicated-cond -Wduplicated-branches -Wuseless-cast -Wlogical-op)
endif()
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${CXX_WARNINGS}>")
# -DSANITIZE=address: AddressSanitizer and UndefinedBehaviorSanitizer. -DSANITIZE=thread: ThreadSanitizer. Each in a
# build directory of its own (tests/check.py builds the unit tests with each).
set(SANITIZE "" CACHE STRING "address (ASan and UBSan) or thread (TSan)")
if(SANITIZE STREQUAL "address")
  # (asan-use-after-return=0: the frames that this check keeps apart from the stack are not aligned to the 64 bytes
  # that the compiler's AVX-512 stores to a local take for granted, and such a store ends the program)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined
                      --param=asan-use-after-return=0)
  add_link_options(-fsanitize=address,undefined)
elseif(SANITIZE STREQUAL "thread")
  add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
  add_link_options(-fsanitize=thread)
elseif(SANITIZE)
  message(FATAL_ERROR "SANITIZE is address or thread, not ${SANITIZE}")
endif()
# compile_commands.json, which the static checks go by (.clang-tidy)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# includes are written from the repository's root: "device/clock.h", "model/run/runner.h"
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
if(REAL_PROCESSES)
  # ggml's and llama.cpp's headers are another project's: the warnings are for this one's code
  include_directories(SYSTEM ${LLAMA}/ggml/include ${LLAMA}/include)
  link_directories(${LLAMA_BIN})
  set(CMAKE_BUILD_RPATH ${LLAMA_BIN})
endif()
# every program in build/ itself, whichever directory lists it: the scripts find them there (emulator's BUILD)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# ctest: the unit tests (tests/CMakeLists.txt), and the simulation's scenarios (simulator/CMakeLists.txt)
enable_testing()

# common/ is headers alone, for every part. The parts, each after what it uses:
add_subdirectory(device)	# the small computer that a node stands for
add_subdirectory(protocol)	# the distributed system's rules
add_subdirectory(formulas)	# the mathematical model's program: survival-odds
add_subdirectory(planning)	# a deployment's plan: how the layers are divided, what a node's memory holds
add_subdirectory(simulator)	# the protocol in one process
if(REAL_PROCESSES)
  add_subdirectory(model)	# the model on one node
  add_subdirectory(runtime)	# the protocol on real nodes; model-info
  add_subdirectory(experiments)	# the model against llama.cpp, and the instruments (its CMakeLists.txt names them)
  add_subdirectory(emulator)	# the emulator's programs in C
endif()
add_subdirectory(tests)		# the unit tests of every part, apart from the code they test
