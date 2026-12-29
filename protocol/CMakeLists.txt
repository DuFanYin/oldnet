# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. One directory
# a part, each over those before it (protocol/README.md):
#   base/        the layout, the names, a request's steps, the settings, the value graph
#   io/          what the protocol asks of the network, the compute side and the storage, and what they answer
#   transport/   the datagram, the pieces of a value, a node's uplink
#   membership/  what a node heard of the others: who is alive, and who is where
#   serving/     the shard a node is on, the run of a request on it, the logs and the request headers it keeps
#   exchange/    the values a node lacks and asks for, and those others ask of it
#   optimize/    what only saves time: attached to the exchange, or called by the node
#   requester/   the endpoint that submits a request
#   node/        a node: its state as one value, its loop, what it hears and says, its memory budget
add_library(protocol STATIC
            base/layout.cpp
            base/names.cpp
            base/settings.cpp
            base/request_steps.cpp
            base/graph.cpp
            transport/datagram.cpp
            transport/pieces.cpp
            transport/uplink.cpp
            membership/peer_records.cpp
            membership/liveness.cpp
            membership/placement.cpp
            membership/roster.cpp
            membership/vacant_shards.cpp
            membership/membership.cpp
            exchange/fetch_table.cpp
            exchange/missing_values.cpp
            exchange/holders.cpp
            exchange/fetch_target.cpp
            exchange/reads_for_peers.cpp
            exchange/local_values.cpp
            exchange/kept_ask_table.cpp
            exchange/provider.cpp
            exchange/fetcher.cpp
            optimize/kept_asks.cpp
            optimize/snapshots.cpp
            serving/stored_objects.cpp
            serving/hosted_shard.cpp
            serving/log.cpp
            serving/request_headers.cpp
            serving/request_reporter.cpp
            serving/lane.cpp
            serving/lane_steps.cpp
            serving/lane_replay.cpp
            serving/run_inputs.cpp
            serving/on_demand_values.cpp
            requester/requester.cpp
            node/memory.cpp
            node/state.cpp
            node/node.cpp
            node/messages.cpp)
# Every file of the protocol holds to the warnings of a part (PART_WARNINGS, the top CMakeLists.txt).
target_compile_options(protocol PRIVATE ${PART_WARNINGS})
