# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. The names
# and datagrams, a node's link up (uplink), the value graph (graph), the coordinator's judgements (rules), a node, a requester, and what a node holds
# at most (memory).
add_library(protocol STATIC layout.cpp settings.cpp request_steps.cpp datagram.cpp uplink.cpp graph.cpp rules.cpp
            node.cpp node_run.cpp node_fetch.cpp node_give.cpp node_coordinator.cpp requester.cpp memory.cpp)
            node.cpp node_run.cpp node_fetch.cpp node_give.cpp node_slices.cpp node_subscribe.cpp node_coordinator.cpp node_catch_up.cpp node_copies.cpp
