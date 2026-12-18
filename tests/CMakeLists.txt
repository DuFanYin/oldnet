# tests/: the unit tests of every part, apart from the code they test, in the source's tree: a file for each unit
# tested, under the path of that unit (tests/protocol/node/delivery/pulling_test.cpp tests
# protocol/node/delivery/pulling.h). Each program's main.cpp is its table, run in order; its harness.h holds its CHECK
# and the fixtures of several files' tests. tests/layers.py checks that no test is anywhere else.

# protocol-tests: each rule on given messages and records, and the layout
add_executable(protocol-tests protocol/main.cpp layout/layout_test.cpp protocol/value_roles_test.cpp
               protocol/request_steps_test.cpp protocol/msg_test.cpp protocol/settings_test.cpp
               protocol/relay_test.cpp protocol/succession_test.cpp protocol/pieces_test.cpp
               protocol/reduce_test.cpp protocol/node/membership/directory_test.cpp
               protocol/node/membership/peer_records_test.cpp protocol/node/membership/request_clients_test.cpp
               protocol/node/assignment/membership_test.cpp protocol/node/values/value_store_test.cpp
               protocol/node/values/dead_end_test.cpp protocol/node/kv_cache/state_chain_test.cpp
               protocol/node/kv_cache/stored_checkpoints_test.cpp protocol/node/kv_cache/state_transfer_test.cpp
               protocol/node/step/computing_test.cpp protocol/node/step/step_computation_test.cpp
               protocol/node/step/head_test.cpp protocol/node/request/client_role_test.cpp
               protocol/node/delivery/pushers_test.cpp protocol/node/delivery/pushing_test.cpp
               protocol/node/delivery/pull_timing_test.cpp protocol/node/delivery/pulling_test.cpp
               protocol/node/delivery/pull_serving_test.cpp protocol/node/delivery/bulk_pulling_test.cpp
               protocol/node/delivery/checkpoint_replication_test.cpp
               protocol/node/delivery/record_exchange_test.cpp protocol/node/delivery/own_record_test.cpp
               protocol/node/delivery/transport_test.cpp protocol/node/node_test.cpp
               protocol/node/prompt_admission_test.cpp protocol/node/node_checks_test.cpp
               protocol/coordinator/node_view_test.cpp protocol/coordinator/decisions_test.cpp
               protocol/coordinator/client_test.cpp protocol/device/client_roles_test.cpp
               protocol/requester/requester_test.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)

# model-tests: the model's parts that need no model file, the device's time charged, what a layout's layers cost
add_executable(model-tests model/main.cpp model/run/graph_cache_test.cpp model/step/inputs_test.cpp model/step/graph_test.cpp
               model/step/stage_plan_test.cpp layout/model_shard_test.cpp layout/layer_costs_test.cpp
               device/pad_test.cpp device/pad_costs_test.cpp)
target_link_libraries(model-tests PRIVATE model)
add_test(NAME model-tests COMMAND model-tests)

# runtime-tests: the runtime's parts that need no model, the device's core, the run's clock
add_executable(runtime-tests runtime/main.cpp runtime/node/fetch_test.cpp runtime/node/rows_test.cpp
               runtime/node/disk_storage_test.cpp runtime/node/cpu_turns_test.cpp runtime/node/node_core_test.cpp
               runtime/run_plan_test.cpp runtime/net_test.cpp runtime/endpoint_test.cpp device/core_test.cpp
               base/clock_test.cpp)
target_link_libraries(runtime-tests PRIVATE node)
add_test(NAME runtime-tests COMMAND runtime-tests)
