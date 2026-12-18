# device/: the small computer a node stands for. Its spec (device.h) and its one core (core.h) are headers, which the
# model, the runtime and the simulator share; how a node is charged the device's time (pad) is charged in a step, and
# joins library model.
target_sources(model PRIVATE pad.cpp)

# pad-bench: one shard's steps with the device's time charged (pad.h)
add_executable(pad-bench pad_bench.cpp)
target_link_libraries(pad-bench PRIVATE node)
