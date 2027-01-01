# tests/: the unit tests of every part, apart from the code they test, in the source's tree: a file for each unit
# tested, under the path of that unit (tests/protocol/base/graph_test.cpp tests protocol/base/graph.h). Each program is
# main.cpp and its files; a test registers itself (tests/check.h) and runs in the order its file defines it, the files
# in the order listed here. A part's harness.h holds the fixtures of several files' tests. tests/layers.py checks that
# no test is anywhere else.

# protocol-tests: the layout, the names and the datagram, the value graph, the judgements on records
# built by hand, what a node hears and holds at most, whose values it takes (the rest of a node's behaviour: the
# simulator's runs, tests/check.py)
add_executable(protocol-tests
               main.cpp
               protocol/base/layout_test.cpp
               protocol/base/names_test.cpp
               protocol/base/formats_test.cpp
               protocol/base/cached_test.cpp
               protocol/base/change_list_test.cpp
               protocol/base/request_steps_test.cpp
               protocol/base/reduce_test.cpp
               protocol/base/settings_test.cpp
               protocol/io/request_marks_test.cpp
               protocol/serving/run_values_test.cpp
               protocol/exchange/reads_for_peers_test.cpp
               protocol/exchange/kept_ask_table_test.cpp
               protocol/exchange/local_values_test.cpp
               protocol/exchange/provider_test.cpp
               protocol/exchange/fetch_table_test.cpp
               protocol/exchange/missing_values_test.cpp
               protocol/exchange/holders_test.cpp
               protocol/exchange/catch_up_test.cpp
               protocol/exchange/fetcher_test.cpp
               protocol/exchange/fetch_target_test.cpp
               protocol/exchange/provider_slots_test.cpp
               protocol/optimize/kept_asks_test.cpp
               protocol/optimize/snapshots_test.cpp
               protocol/transport/datagram_test.cpp
               protocol/membership/peer_records_test.cpp
               protocol/membership/liveness_test.cpp
               protocol/membership/placement_test.cpp
               protocol/membership/roster_test.cpp
               protocol/membership/vacant_shards_test.cpp
               protocol/membership/membership_test.cpp
               protocol/base/graph_test.cpp
               protocol/transport/pieces_test.cpp
               protocol/transport/uplink_test.cpp
               protocol/serving/log_test.cpp
               protocol/serving/request_headers_test.cpp
               protocol/serving/on_demand_values_test.cpp
               protocol/serving/run_inputs_test.cpp
               protocol/serving/lane_test.cpp
               protocol/serving/request_reporter_test.cpp
               protocol/serving/stored_objects_test.cpp
               protocol/serving/hosted_shard_test.cpp
               protocol/requester/requester_test.cpp
               protocol/node/state_test.cpp
               protocol/node/node_lane_test.cpp
               protocol/node/node_logs_test.cpp
               protocol/node/node_storage_test.cpp
               protocol/node/node_asks_test.cpp
               protocol/node/node_pieces_test.cpp
               protocol/node/node_messages_test.cpp
               protocol/node/memory_test.cpp
               protocol/node/held_memory_test.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)

if(REAL_PROCESSES)
# model-tests: the model's parts that need no model file, and what the planning reckons of them
add_executable(model-tests
               main.cpp
               model/run/graph_cache_test.cpp
               model/step/inputs_test.cpp
               model/step/stage_plan_test.cpp
               model/shard_test.cpp
               model/tensor_table_test.cpp
               model/weights_test.cpp
               model/run/runner_test.cpp
               model/kv_cache_test.cpp
               model/costs/costs_test.cpp
               model/gguf_model_test.cpp
               model/step/graph_test.cpp)	# last: its threads (OpenMP's) stay, spinning, after it
target_link_libraries(model-tests PRIVATE model planning)
add_test(NAME model-tests COMMAND model-tests)

# kv-cache-check: a KV cache saved and loaded by another node on the real model, and what that costs. No ctest: it needs
# the model's files
add_executable(kv-cache-check
               model/costs/kv_cache_check.cpp
               ${CMAKE_SOURCE_DIR}/experiments/llama/model_check/local_nodes.cpp)
target_link_libraries(kv-cache-check PRIVATE model protocol)
endif()

# planning-tests: the planning on made-up data, no model: the data as a file, what a layout's layers cost a node, their
# division, a layout's budget, the ranges of the numbers chosen, how long a step takes, how long a recovery may take
add_executable(planning-tests
               main.cpp
               planning/model_data_test.cpp
               planning/stage_test.cpp
               planning/budget_test.cpp
               planning/numbers_test.cpp
               planning/step_time_test.cpp
               planning/recovery_bound_test.cpp)
target_link_libraries(planning-tests PRIVATE planning)
add_test(NAME planning-tests COMMAND planning-tests)

if(REAL_PROCESSES)
# runtime-tests: the runtime's parts that need no model file, a small device emulated, the device's facts, the run's
# clock
add_executable(runtime-tests
               main.cpp
               runtime/node/allreduce_wait_test.cpp
               runtime/node/storage_thread_test.cpp
               runtime/node/disk_storage_test.cpp
               runtime/node/stored_files_test.cpp
               runtime/node/compute_test.cpp
               runtime/node/budget_test.cpp
               runtime/node/cpu_turns_test.cpp
               runtime/node/shard_test.cpp
               runtime/emulated/core_test.cpp
               runtime/emulated/network_test.cpp
               runtime/emulated/device_cache_test.cpp
               runtime/emulated/host_costs_test.cpp
               runtime/emulated/host_meter_test.cpp
               runtime/emulated/measure_costs_test.cpp
               runtime/emulated/compute_device_test.cpp
               runtime/emulated/charged_steps_test.cpp
               runtime/emulated/device_test.cpp
               runtime/run_plan_test.cpp
               runtime/log_test.cpp
               runtime/loop_test.cpp
               runtime/udp_socket_test.cpp
               runtime/udp_network_test.cpp
               runtime/requester/number_test.cpp
               runtime/requester/token_files_test.cpp
               common/line_test.cpp
               device/core_test.cpp
               device/clock_test.cpp
               device/storage_test.cpp
               device/kinds_test.cpp
               device/device_lines_test.cpp)
target_link_libraries(runtime-tests PRIVATE emulated)
add_test(NAME runtime-tests COMMAND runtime-tests)
endif()

# simulator-tests: the simulator's parts on runs built by hand: the simulated network, the made-up model, the moments a
# fault is aimed at, what the oracle takes for true and what it says, a run's settings by its plan, the faults a seed
# draws, a run's events
add_executable(simulator-tests
               main.cpp
               simulator/base/rng_test.cpp
               simulator/model/fake_values_test.cpp
               simulator/model/model_on_layout_test.cpp
               simulator/model/reference_test.cpp
               simulator/network/network_test.cpp
               simulator/node/device_test.cpp
               simulator/node/compute_test.cpp
               simulator/node/storage_test.cpp
               simulator/cluster/moments_test.cpp
               simulator/cluster/faults_test.cpp
               simulator/cluster/simulated_cluster_test.cpp
               simulator/oracle/ground_truth_test.cpp
               simulator/oracle/resource_shares_test.cpp
               simulator/oracle/recovery_pace_test.cpp
               simulator/oracle/oracle_test.cpp
               simulator/run/options_test.cpp
               simulator/run/run_facts_test.cpp
               simulator/run/run_rates_test.cpp
               simulator/run/build_test.cpp
               simulator/run/events_test.cpp
               simulator/scenarios/random_test.cpp
               simulator/scenarios/batch_settings_test.cpp)
target_link_libraries(simulator-tests PRIVATE simulator)
add_test(NAME simulator-tests COMMAND simulator-tests)

# common-tests: what every part shares that is no line of a process's output: the vector and the grid found by ints, a
# number as another type of number, the preconditions, a map's entry, a program's options
add_executable(common-tests
               main.cpp
               common/indexed_vector_test.cpp
               common/grid_test.cpp
               common/enum_array_test.cpp
               common/numbers_test.cpp
               common/expect_test.cpp
               common/find_in_test.cpp
               common/options_test.cpp)
add_test(NAME common-tests COMMAND common-tests)
