# simulator/: the protocol in one process, with a made-up network and compute and virtual time
# in three layers: the world (here), the judge of a run (judge/), the runs (runs/)
add_executable(simulate fake_network.cpp world_environment.cpp fake_storage.cpp fake_compute.cpp world.cpp judge/facts.cpp
               judge/judge.cpp judge/invariants.cpp runs/main.cpp runs/options.cpp runs/faults.cpp runs/run.cpp
               runs/suite.cpp runs/random.cpp runs/odds.cpp runs/net_check.cpp runs/judge_check.cpp)
target_link_libraries(simulate PRIVATE protocol)
