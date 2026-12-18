# protocol/: the distributed system's rules; it knows nothing of the model, does no I/O and reads no clock. Here is
# what a run's nodes and clients share; node/ is a node, client/ a request's client (tests/layers.py: neither
# includes the other). The layout (layout/layout.cpp) joins the library.
add_library(protocol STATIC settings.cpp request_steps.cpp msg.cpp pieces.cpp link.cpp relay.cpp collected_tokens.cpp succession.cpp
            node/value_roles.cpp node/node_log.cpp node/directory.cpp node/contacts.cpp node/transport.cpp
            node/stored_checkpoints.cpp node/membership.cpp
            node/value_wait.cpp node/peer_arrivals.cpp node/peer_records.cpp node/kept_values.cpp node/step_computation.cpp node/state_recovery.cpp node/node_request.cpp
            node/pushers.cpp node/own_record.cpp node/prompt_admission.cpp node/pulling.cpp node/bulk_pulling.cpp node/pushing.cpp node/pull_serving.cpp
            node/node.cpp node/node_records.cpp node/node_values.cpp node/node_compute.cpp node/node_states.cpp node/node_checks.cpp client/node_view.cpp client/decisions.cpp client/client.cpp
            requester/requester.cpp device/client_roles.cpp)

# protocol-tests: each rule on given messages and records; each part's tests beside it, their table test_main.cpp
add_executable(protocol-tests test_main.cpp msg_test.cpp node/directory_test.cpp client/client_test.cpp node/node_test.cpp
               checkpoints_test.cpp relay_test.cpp node/pieces_test.cpp client_role_test.cpp node/node_checks_test.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)
