# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. Here is
# what a run's nodes and clients share; node/ is a node, coordinator/ a request's client (tests/layers.py:
# neither includes the other). The layout (layout/layout.cpp) joins the library.
add_library(protocol STATIC settings.cpp request_steps.cpp msg.cpp trace.cpp pieces.cpp link.cpp relay.cpp collected_tokens.cpp succession.cpp value_roles.cpp
            # a node, its layers from the lowest (tests/layers.py)
            node/base/node_log.cpp
            node/membership/directory.cpp node/membership/contacts.cpp
            node/membership/peer_records.cpp node/membership/peer_arrivals.cpp
            node/assignment/membership.cpp
            node/values/value_store.cpp node/values/dead_end.cpp
            node/kv_cache/stored_checkpoints.cpp node/kv_cache/value_wait.cpp node/kv_cache/shard_state.cpp
            node/kv_cache/state_recovery.cpp node/kv_cache/state_chain.cpp node/kv_cache/state_transfer.cpp
            node/step/step_computation.cpp node/step/computing.cpp
            node/request/client_role.cpp
            node/delivery/transport.cpp node/delivery/late_receivers.cpp node/delivery/asked_peers.cpp
            node/delivery/checkpoint_replication.cpp node/delivery/pushers.cpp node/delivery/own_record.cpp
            node/delivery/pushing.cpp node/delivery/pull_serving.cpp node/delivery/bulk_pulling.cpp node/delivery/pull_timing.cpp
            node/delivery/pulling.cpp node/delivery/record_exchange.cpp
            node/prompt_admission.cpp node/node.cpp node/node_records.cpp node/node_values.cpp node/node_compute.cpp
            node/node_states.cpp node/node_checks.cpp
            coordinator/node_view.cpp coordinator/decisions.cpp coordinator/client.cpp
            requester/requester.cpp device/client_roles.cpp)
