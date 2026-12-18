# runtime/: the protocol on real nodes and requesters, two kinds of process. Here is what both need (sockets, the log,
# the loop, the process, the plan, the endpoint and the node's core it charges): library runtime. node/ is a node's own
# (the compute side on the model, its shard, its CPU's turns, its storage, fetching shards, the tables' rows across the
# network; its memory's budget, layout/node_budget.cpp, joins it): library node and program compute-node, which holds
# the clients its device takes the role of too. requester/ is program requester, which has no model and links no ggml
# (tests/layers.py: it includes nothing of node/).
add_library(runtime STATIC net.cpp log.cpp loop.cpp process.cpp run_plan.cpp endpoint.cpp node_core.cpp)
target_link_libraries(runtime PUBLIC protocol pthread)
add_library(node STATIC node/compute.cpp node/shard.cpp node/cpu_turns.cpp node/disk_storage.cpp node/fetch.cpp
            node/rows.cpp)
target_link_libraries(node PUBLIC runtime model)

add_executable(compute-node node/node.cpp)
target_link_libraries(compute-node PRIVATE node)
add_executable(requester requester/requester.cpp)
target_link_libraries(requester PRIVATE runtime)

# runtime-tests: the runtime's parts that need no model
add_executable(runtime-tests runtime_tests.cpp)
target_link_libraries(runtime-tests PRIVATE node)
add_test(NAME runtime-tests COMMAND runtime-tests)
