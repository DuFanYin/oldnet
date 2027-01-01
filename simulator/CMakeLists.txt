# simulator/: the protocol in one process, with a made-up network and compute and virtual time, in layers: the cluster
# (cluster/), the oracle of a run (oracle/), building runs and judging them (run/), and what it runs (scenarios/):
# library simulator; the program, main.cpp, on all of it
add_library(simulator STATIC
            model/fake_model.cpp
            model/model_on_layout.cpp
            model/reference.cpp
            network/network.cpp
            node/environment.cpp
            node/work_meter.cpp
            node/device.cpp
            node/storage.cpp
            node/compute.cpp
            node/node.cpp
            cluster/moments.cpp
            cluster/simulated_cluster.cpp
            cluster/faults.cpp
            oracle/ground_truth.cpp
            oracle/recovery_rates.cpp
            oracle/recovery_facts.cpp
            oracle/stage_logs.cpp
            oracle/resource_shares.cpp
            oracle/recovery_part.cpp
            oracle/expected_step_time.cpp
            oracle/step_schedule.cpp
            oracle/expected_catch_up.cpp
            oracle/copy_pace.cpp
            oracle/step_pace.cpp
            oracle/core_pace.cpp
            oracle/recovery_pace.cpp
            oracle/oracle.cpp
            run/options.cpp
            run/run_facts.cpp
            run/run_rates.cpp
            run/build.cpp
            run/report.cpp
            run/account.cpp
            run/protocol_cost.cpp
            run/roster_convergence.cpp
            run/liveness_ages.cpp
            run/run.cpp
            scenarios/suite.cpp
            scenarios/random.cpp)
target_link_libraries(simulator PUBLIC planning protocol)
add_executable(simulate main.cpp)
target_link_libraries(simulate PRIVATE simulator)

# ctest's: the simulation's scenarios (a few minutes)
add_test(NAME simulation-suite COMMAND simulate --suite)
