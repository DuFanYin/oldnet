# device/: the small computer that a node stands for: its spec, clock, core, network and storage. Most of it is headers.
# The library is what reads the kinds of device that a run is given.
add_library(device STATIC kinds.cpp)
# device-info gives the devices' numbers to the programs in Python (device_info.cpp).
add_executable(device-info device_info.cpp)
target_link_libraries(device-info PRIVATE device)
foreach(target device device-info)
  target_compile_options(${target} PRIVATE ${PART_WARNINGS})
endforeach()
