# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. Here is
# what a run's nodes and coordinators share; node/ is a node, coordinator/ a request's coordinator (tests/layers.py:
# neither includes the other).
add_library(protocol STATIC layout.cpp settings.cpp request_steps.cpp msg.cpp leave_guard.cpp trace.cpp pieces.cpp link.cpp relay.cpp collected_tokens.cpp succession.cpp value_roles.cpp
            # a node, its layers from the lowest (tests/layers.py)
            node/membership/directory.cpp node/membership/contacts.cpp
            node/membership/peer_records.cpp
            node/assignment/assignment.cpp
            node/values/value_store.cpp node/values/value_wait.cpp node/values/lost.cpp
            node/kv_cache/stored_checkpoints.cpp node/kv_cache/kv_cache_state.cpp
            node/kv_cache/kv_cache_source.cpp
            node/step/step_computation.cpp
            node/request/locations.cpp node/request/actions.cpp node/request/kv_cache_chain.cpp node/request/computing.cpp node/request/coordinator_role.cpp
            node/delivery/transport.cpp node/delivery/receiving.cpp node/delivery/asked_peers.cpp node/delivery/peer_arrivals.cpp node/delivery/kv_cache_transfer.cpp
            node/delivery/checkpoint_replication.cpp node/delivery/value_msgs.cpp node/delivery/own_record.cpp
            node/delivery/pull_serving.cpp node/delivery/checkpoint_copies.cpp
            node/delivery/bulk_pulling.cpp node/delivery/pull_timing.cpp node/delivery/pulling.cpp
            node/delivery/record_exchange.cpp
            # pushing: the one optimization that is a layer of its own, over the core (tests/layers.py)
            node/pushing/late_receivers.cpp node/pushing/pushing_nodes.cpp node/pushing/pushing.cpp
            node/policies.cpp node/node.cpp node/node_records.cpp node/node_values.cpp node/node_compute.cpp
            node/node_states.cpp node/node_checks.cpp
            coordinator/node_view.cpp coordinator/decisions.cpp coordinator/coordinator.cpp coordinator/coordinator_checks.cpp
            requester/requester.cpp device/coordinator_roles.cpp)
