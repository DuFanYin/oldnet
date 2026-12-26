# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. One directory
# a part, each over those before it: base/ (the layout, the names, a request's steps, the settings, the value graph),
# io/ (what the protocol asks of the network, the compute side and the storage, and what they answer), transport/ (the datagram, a node's link up), evidence/ (what a node heard of the others, and what it sends), exchange/ (the values a node
# holds, takes and gives), serving/ (where a node serves, a request's run on it, the checkpoints and the logs it keeps), coordinator/ (the coordinator's judgements
# holds, takes and gives), serving/ (where a node serves, a request's run on it, the logs and the requests' headers it keeps), coordinator/ (the coordinator's judgements
# and its role), requester/. The files here are over every directory: a node (node.cpp), and with it what it holds at most.
add_library(protocol STATIC
            base/layout.cpp base/settings.cpp base/request_steps.cpp base/graph.cpp
            transport/datagram.cpp transport/uplink.cpp
            evidence/roster.cpp evidence/vacancies.cpp evidence/peers.cpp evidence/sender.cpp
            exchange/fetch.cpp exchange/sources.cpp exchange/giving.cpp exchange/asking.cpp
            serving/residence.cpp serving/log.cpp serving/run.cpp serving/run_checkpoints.cpp serving/run_exchange.cpp serving/weights_exchange.cpp serving/logs_exchange.cpp
            serving/residence.cpp serving/log.cpp serving/headers.cpp serving/run.cpp serving/run_exchange.cpp serving/weights_exchange.cpp serving/logs_exchange.cpp
            coordinator/coordinator.cpp
            requester/requester.cpp
            node.cpp)
