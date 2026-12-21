# tests/: the unit tests of every part, apart from the code they test, in the source's tree: a file for each unit
# tested, under the path of that unit (tests/protocol/node/delivery/pulling_test.cpp tests
# protocol/node/delivery/pulling.h). Each program is main.cpp and its files; a test registers itself (tests/check.h)
# and runs in the order its file defines it, the files in the order listed here. A part's harness.h holds the
# fixtures of several files' tests. tests/layers.py checks that no test is anywhere else.

# protocol-tests: each rule on given messages and records, and the layout
add_executable(protocol-tests main.cpp protocol/layout_test.cpp protocol/value_roles_test.cpp
               protocol/request_steps_test.cpp protocol/msg_test.cpp protocol/msg_wire_test.cpp
               protocol/settings_test.cpp
               protocol/relay_test.cpp protocol/succession_test.cpp protocol/pieces_test.cpp
               protocol/reduce_test.cpp protocol/node/membership/directory_test.cpp protocol/node/membership/contacts_test.cpp
               protocol/node/membership/peer_records_test.cpp protocol/node/membership/request_coordinators_test.cpp
               protocol/node/assignment/assignment_test.cpp protocol/node/values/value_store_test.cpp
               protocol/node/values/lost_test.cpp protocol/node/request/kv_cache_chain_test.cpp protocol/node/request/locations_test.cpp
               protocol/node/kv_cache/stored_checkpoints_test.cpp protocol/node/delivery/request_delivery_test.cpp
               protocol/node/request/computing_test.cpp protocol/node/step/step_computation_test.cpp
               protocol/node/step/head_test.cpp protocol/node/request/coordinator_role_test.cpp
               protocol/node/delivery/pull_timing_test.cpp protocol/node/delivery/pulling_test.cpp
               protocol/node/delivery/pull_serving_test.cpp protocol/node/delivery/bulk_pulling_test.cpp
               protocol/node/delivery/shard_pulling_test.cpp protocol/node/delivery/table_rows_test.cpp
               protocol/node/delivery/record_exchange_test.cpp protocol/node/delivery/own_record_test.cpp
               protocol/node/delivery/transport_test.cpp protocol/node/pushing/pushing_nodes_test.cpp
               protocol/node/pushing/pushing_test.cpp
               protocol/node/node_test.cpp
               protocol/node/policies_test.cpp protocol/node/node_checks_test.cpp
               protocol/coordinator/node_view_test.cpp protocol/coordinator/decisions_test.cpp
               protocol/coordinator/coordinator_test.cpp protocol/coordinator/coordinator_checks_test.cpp protocol/device/coordinator_roles_test.cpp
               protocol/requester/requester_test.cpp protocol/link_test.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)

# model-tests: the model's parts that need no model file, the device's time charged, what a layout's layers cost
add_executable(model-tests main.cpp model/run/graph_cache_test.cpp model/step/inputs_test.cpp model/step/stage_plan_test.cpp
               model/shard_test.cpp model/costs/layer_costs_test.cpp model/run/pad_test.cpp model/run/host_costs_test.cpp
               model/step/graph_test.cpp)	# last: its threads (OpenMP's) stay, spinning, after it
target_link_libraries(model-tests PRIVATE model)
add_test(NAME model-tests COMMAND model-tests)

# runtime-tests: the runtime's parts that need no model, the device's core, the run's clock
add_executable(runtime-tests main.cpp runtime/node/allreduce_handoff_test.cpp runtime/node/disk_storage_test.cpp runtime/node/cpu_turns_test.cpp runtime/device_test.cpp
               runtime/run_plan_test.cpp runtime/net_test.cpp runtime/endpoint_test.cpp device/core_test.cpp
               device/clock_test.cpp device/memory_test.cpp device/storage_test.cpp)
target_link_libraries(runtime-tests PRIVATE node)
add_test(NAME runtime-tests COMMAND runtime-tests)

# simulator-tests: the simulator's parts on runs built by hand: the simulated network, the oracle's times
add_executable(simulator-tests main.cpp simulator/cluster/network_test.cpp simulator/cluster/fake_model_test.cpp
               simulator/oracle/ground_truth_test.cpp)
target_link_libraries(simulator-tests PRIVATE simulator)
add_test(NAME simulator-tests COMMAND simulator-tests)
