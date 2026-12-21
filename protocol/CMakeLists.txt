# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. The names
# and datagrams, the value graph (graph), the coordinator's judgements (rules), a node, a requester, and what a node holds
# at most (memory).
add_library(protocol STATIC layout.cpp settings.cpp request_steps.cpp datagram.cpp graph.cpp rules.cpp node.cpp node_talk.cpp
            requester.cpp memory.cpp)
