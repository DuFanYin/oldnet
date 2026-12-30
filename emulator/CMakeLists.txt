# emulator/: the emulator's programs in C (the rest of it is Python). launch enters an emulated node's network
# namespace and groups and execs a program there; burn keeps a hardware thread busy beside the nodes; the probes
# measure the nodes from inside: a link's delay (measure/), and what the emulator's checks look at (validate/).
# They are in build/probes/
add_executable(launch kernel/launch.c)
add_executable(burn kernel/burn.c)
foreach(source measure/probes/latency validate/probes/matvec validate/probes/stream validate/probes/scheduling)
  get_filename_component(probe ${source} NAME)
  add_executable(probe-${probe} ${source}.c)
  target_link_libraries(probe-${probe} PRIVATE m)
  set_target_properties(probe-${probe} PROPERTIES
                        OUTPUT_NAME ${probe}
                        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/probes)
endforeach()
