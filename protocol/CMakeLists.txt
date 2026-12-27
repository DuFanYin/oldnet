# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. One directory
# a part, each over those before it: base/ (the layout, the names, a request's steps, the settings, the value graph),
# io/ (what the protocol asks of the network, the compute side and the storage, and what they answer), transport/ (the datagram, a node's link up), evidence/ (what a node heard of the others), exchange/ (the values a node
# holds, takes and gives), optimize/ (what only saves time, attached to the exchange), serving/ (where a node serves, a request's run on it, the logs and the requests' headers it keeps),
# requester/, and over them all node/ (a node: its state as one value, its loop, what it hears and says, what it holds).
add_library(protocol STATIC
            base/layout.cpp base/names.cpp base/settings.cpp base/request_steps.cpp base/graph.cpp
            transport/datagram.cpp transport/uplink.cpp
            evidence/placement.cpp evidence/roster.cpp evidence/vacancies.cpp evidence/peers.cpp
            exchange/fetch.cpp exchange/wants.cpp exchange/holders.cpp exchange/whom.cpp exchange/holdings.cpp exchange/give.cpp exchange/giving.cpp exchange/asking.cpp
            optimize/kept_asks.cpp
            serving/residence.cpp serving/log.cpp serving/headers.cpp serving/told.cpp serving/run.cpp serving/step.cpp serving/replay.cpp serving/needs.cpp serving/jobs.cpp
            requester/requester.cpp
            node/state.cpp node/node.cpp node/talk.cpp)
