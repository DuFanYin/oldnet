# runtime/: the protocol on real nodes and requesters, two kinds of process. Here is what both need (sockets, the log,
# the loop, the process, the plan, the endpoint): library runtime. node/ is a node's own (the compute side on the model,
# its shard, its CPU's turns, its storage, the plan's budget on its model): library node and program compute-node.
# emulated/ makes a node last as long as a small device: library emulated. Only the programs that stand for one link it.
# requester/ is program requester, which has no model and links no ggml
# (tests/layers.py: it includes nothing of node/).
add_library(runtime STATIC
            udp_socket.cpp
            log.cpp
            loop.cpp
            process.cpp
            run_plan.cpp
            udp_network.cpp)
target_link_libraries(runtime PUBLIC planning protocol pthread)
add_library(node STATIC
            node/compute.cpp
            node/shard.cpp
            node/cpu_turns.cpp
            node/storage_thread.cpp
            node/disk_storage.cpp
            node/budget.cpp)
target_link_libraries(node PUBLIC runtime model)
add_library(emulated STATIC
            emulated/core.cpp
            emulated/network.cpp
            emulated/host_costs.cpp
            emulated/host_meter.cpp
            emulated/measure_costs.cpp
            emulated/compute_device.cpp
            emulated/device.cpp)
target_link_libraries(emulated PUBLIC node)

add_executable(compute-node node/node.cpp)
target_link_libraries(compute-node PRIVATE emulated)
# model-info: what a model holds, and what a node of a layout holds of it, by a real node's budget
add_executable(model-info node/model_info.cpp)
target_link_libraries(model-info PRIVATE node)
add_executable(requester requester/requester.cpp)
target_link_libraries(requester PRIVATE runtime)
