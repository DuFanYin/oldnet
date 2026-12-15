# src/emulator/: the emulator's programs in C (the rest of it is Python). launch enters an emulated node's network
# namespace and groups and execs a program there; burn keeps a hardware thread busy beside the nodes (cgroup.py);
# the probes are what the emulator's checks run in the nodes (validate/), in build/probes/
add_executable(launch launch.c)
add_executable(burn burn.c)
foreach(probe matvec stream latency scheduling)
  add_executable(probe-${probe} validate/probes/${probe}.c)
  target_link_libraries(probe-${probe} PRIVATE m)
  set_target_properties(probe-${probe} PROPERTIES OUTPUT_NAME ${probe} RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/probes)
endforeach()
