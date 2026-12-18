# simulator/: the protocol in one process, with a made-up network and compute and virtual time, in layers: the cluster
# (cluster/), the oracle of a run (oracle/), building runs and judging them (here), and what it runs (scenarios/):
# library simulator; the program, main.cpp, on all of it
add_library(simulator STATIC cluster/fake_network.cpp cluster/simulation_environment.cpp cluster/machine.cpp
            cluster/fake_storage.cpp cluster/fake_compute.cpp cluster/simulated_cluster.cpp cluster/faults.cpp
            oracle/ground_truth.cpp oracle/oracle.cpp oracle/invariants.cpp options.cpp run.cpp scenarios/suite.cpp
            scenarios/random.cpp)
target_link_libraries(simulator PUBLIC protocol)
add_executable(simulate main.cpp)
target_link_libraries(simulate PRIVATE simulator)

# ctest's: the simulation's scenarios (a few minutes)
add_test(NAME simulation-suite COMMAND simulate --suite)
# a checkpoint off its shard: node 3 fetched shard 2 (its nodes 5 and 8 killed, 2 restarting), made X(2, 0) there and
# restarted on its home shard 0 with it in its storage. Its copies to shard 2's storers off the shard (1 and 10; 4 is
# killed, 7 restarting) are cut, from when node 3 is ready on shard 2 (21.04 s) to before the first copy goes (21.21 s),
# so node 3 is its only holder, and X(·, 0) the completed checkpoint. Request 1's coordinator is on node 10 (the first of its
# order, node 8, was killed before the request began: the next took the role over). Once shard 2's nodes have failed, the
# node put there takes the empty KV cache and finds it at a lost value (the prompt's values are no longer kept); the coordinator
# recomputes from X(·, 0) and tells that node that node 3 holds X(2, 0), which it pulls (whoever holds a checkpoint gives
# it). Nodes 1, 3, 7 and 10 are left at the end: S + 1, one for the coordinator. (First written with a setting for it, and a twin
# with it off that recomputed from the start)
set(ANY_LOCATION --stages 3 --P 1 --replication 2 --spares 5 --store 2 --prompt 7 --n-gen 1000
    --set checkpoint_every=1000 --set retention_steps=2000 --fault kill:5@0.5 --fault kill:8@0.5 --fault kill:4@0.5
    --fault restart:2@0.5-60 --fault restart:7@0.5-90 --fault "cut:1,10|3@21.1-60" --fault restart:3@120-121
    --fault kill:0@140 --fault kill:6@140 --fault kill:2@150)
add_test(NAME simulation-any-location COMMAND simulate ${ANY_LOCATION})
# every feature that only saves time switched off (docs/protocol.md, Settings): nothing pushed, every value pulled; no
# slices, no parity, no partial sums kept before their all-reduce, no KV cache from a node of the shard, no question
# through a third node, no catch-up hint, the coordinator asking nobody of a silent node. 3 stages of 2 shards, two nodes a
# shard, 1% loss, a node down from 8 s to 15 s and another killed at 12 s: the request still ends with the reference's
# tokens, every shard's KV cache bit for bit, only later
set(ALL_OFF --stages 3 --P 2 --replication 2 --spares 2 --store 2 --prompt 12 --n-gen 24 --loss 0.01
    --set checkpoint_every=4 --set pushing_nodes=0 --set slices=off --set parity=off --set early_partials_kb=0
    --set kv_cache_transfer=off --set relay=off --set catch_up_hint=off --set ask_neighbours=off
    --fault restart:3@8-15 --fault kill:4@12)
add_test(NAME simulation-all-off COMMAND simulate ${ALL_OFF})
