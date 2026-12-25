# simulator/: the protocol in one process, with a made-up network and compute and virtual time, in layers: the cluster
# (cluster/), the oracle of a run (oracle/), building runs and judging them (here), and what it runs (scenarios/):
# library simulator; the program, main.cpp, on all of it
add_library(simulator STATIC cluster/world.cpp cluster/reference.cpp cluster/network.cpp cluster/machine.cpp
            cluster/storage.cpp cluster/compute.cpp cluster/moments.cpp cluster/simulated_cluster.cpp cluster/faults.cpp
            oracle/ground_truth.cpp oracle/oracle.cpp options.cpp run.cpp report.cpp scenarios/suite.cpp scenarios/random.cpp)
target_link_libraries(simulator PUBLIC planning protocol)
add_executable(simulate main.cpp)
target_link_libraries(simulate PRIVATE simulator)

# ctest's: the simulation's scenarios (a few minutes)
add_test(NAME simulation-suite COMMAND simulate --suite)
