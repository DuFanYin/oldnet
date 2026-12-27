# tests/: the unit tests of every part, apart from the code they test, in the source's tree: a file for each unit
# tested, under the path of that unit (tests/protocol/base/graph_test.cpp tests protocol/base/graph.h). Each program is main.cpp
# and its files; a test registers itself (tests/check.h) and runs in the order its file defines it, the files in the
# order listed here. A part's harness.h holds the fixtures of several files' tests. tests/layers.py checks that no test
# is anywhere else.

# protocol-tests: the layout, the names and the datagram, the value graph, the judgements on records
# built by hand, what a node hears and holds at most, whose values it takes (the rest of a node's behaviour: the
# simulator's runs, tests/check.sh)
add_executable(protocol-tests main.cpp protocol/base/layout_test.cpp protocol/base/names_test.cpp protocol/base/formats_test.cpp protocol/base/cached_test.cpp protocol/base/request_steps_test.cpp protocol/base/reduce_test.cpp
               protocol/base/settings_test.cpp protocol/serving/values_test.cpp protocol/exchange/reads_test.cpp protocol/exchange/give_test.cpp protocol/exchange/holdings_test.cpp protocol/exchange/giving_test.cpp protocol/exchange/fetch_test.cpp protocol/exchange/wants_test.cpp protocol/exchange/holders_test.cpp protocol/exchange/asking_test.cpp protocol/exchange/whom_test.cpp protocol/exchange/slots_test.cpp protocol/optimize/kept_asks_test.cpp protocol/transport/datagram_test.cpp protocol/evidence/evidence_test.cpp protocol/evidence/hearsay_test.cpp protocol/evidence/placement_test.cpp protocol/evidence/roster_test.cpp protocol/evidence/vacancies_test.cpp protocol/evidence/peers_test.cpp protocol/base/graph_test.cpp
               protocol/transport/uplink_test.cpp protocol/serving/log_test.cpp protocol/serving/headers_test.cpp protocol/serving/jobs_test.cpp protocol/serving/needs_test.cpp protocol/serving/run_test.cpp protocol/serving/told_test.cpp protocol/serving/residence_test.cpp
               protocol/requester/requester_test.cpp protocol/node/state_test.cpp protocol/node/node_test.cpp)
target_link_libraries(protocol-tests PRIVATE protocol)
add_test(NAME protocol-tests COMMAND protocol-tests)

# model-tests: the model's parts that need no model file, the device's time charged
add_executable(model-tests main.cpp model/run/graph_cache_test.cpp model/step/inputs_test.cpp model/step/stage_plan_test.cpp
               model/shard_test.cpp model/run/pad_test.cpp model/run/host_costs_test.cpp model/run/runner_test.cpp
               model/step/graph_test.cpp)	# last: its threads (OpenMP's) stay, spinning, after it
target_link_libraries(model-tests PRIVATE model)
add_test(NAME model-tests COMMAND model-tests)

# planning-tests: the planning on made-up data, no model: the data as a file, what a layout's layers cost a node, their
# division, a layout's budget, the ranges of the numbers chosen
add_executable(planning-tests main.cpp planning/model_data_test.cpp planning/stage_test.cpp planning/budget_test.cpp planning/numbers_test.cpp)
target_link_libraries(planning-tests PRIVATE planning)
add_test(NAME planning-tests COMMAND planning-tests)

# runtime-tests: the runtime's parts that need no model, the device's core, the run's clock
add_executable(runtime-tests main.cpp runtime/node/allreduce_handoff_test.cpp runtime/node/disk_storage_test.cpp runtime/node/cpu_turns_test.cpp runtime/node/shard_test.cpp runtime/device_test.cpp
               runtime/run_plan_test.cpp runtime/net_test.cpp runtime/endpoint_test.cpp device/line_test.cpp device/core_test.cpp
               device/clock_test.cpp device/memory_test.cpp device/storage_test.cpp device/kinds_test.cpp)
target_link_libraries(runtime-tests PRIVATE node)
add_test(NAME runtime-tests COMMAND runtime-tests)

# simulator-tests: the simulator's parts on runs built by hand: the simulated network, the made-up model, the moments a
# fault is aimed at, what the oracle takes for true and what it says, a run's settings by its plan, the faults a seed
# draws, a run's events
add_executable(simulator-tests main.cpp simulator/model/fake_model_test.cpp simulator/model/model_on_layout_test.cpp
               simulator/network/network_test.cpp simulator/node/machine_test.cpp simulator/node/compute_test.cpp simulator/node/storage_test.cpp simulator/cluster/moments_test.cpp
               simulator/cluster/faults_test.cpp simulator/cluster/simulated_cluster_test.cpp simulator/oracle/ground_truth_test.cpp
               simulator/oracle/pace_test.cpp simulator/oracle/oracle_test.cpp simulator/run/build_test.cpp simulator/run/events_test.cpp simulator/scenarios/random_test.cpp)
target_link_libraries(simulator-tests PRIVATE simulator)
add_test(NAME simulator-tests COMMAND simulator-tests)
