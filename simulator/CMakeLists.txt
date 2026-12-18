# simulator/: the protocol in one process, with a made-up network and compute and virtual time, in layers: the world
# (world/), the judge of a run (judge/), the program that builds runs and judges them (here), and what it runs
# (scenarios/)
add_executable(simulate world/fake_network.cpp world/world_environment.cpp world/fake_storage.cpp world/fake_compute.cpp
               world/world.cpp judge/facts.cpp judge/judge.cpp judge/invariants.cpp main.cpp options.cpp
               scenarios/faults.cpp run.cpp scenarios/suite.cpp scenarios/random.cpp scenarios/odds.cpp
               scenarios/net_check.cpp scenarios/judge_check.cpp)
target_link_libraries(simulate PRIVATE protocol)

# ctest's: the simulation's scenarios (a few minutes)
add_test(NAME simulation-suite COMMAND simulate --suite)
add_test(NAME simulation-net COMMAND simulate --check-net)
add_test(NAME simulation-judge COMMAND simulate --check-judge)
# a checkpoint off its shard: node 3 fetched shard 2 (its nodes 5 and 8 killed, 2 restarting), made X(2, 0) there and
# restarted on its home shard 0 with it in its storage. Its copies to shard 2's storers off the shard (1 and 10; 4 is
# killed, 7 restarting) are cut, from when node 3 is ready on shard 2 (21.04 s) to before the first copy goes (21.21 s),
# so node 3 is its only holder, and X(·, 0) the common checkpoint. Request 1's client is on node 10 (the first of its
# order, node 8, was killed before the request began: the next took the role over). Once shard 2's nodes are gone, the
# node put there takes the empty state and finds it at a dead end (the prompt's values are no longer kept); the client
# recomputes from X(·, 0) and tells that node that node 3 holds X(2, 0), which it pulls (whoever holds a checkpoint gives
# it). Nodes 1, 3, 7 and 10 are left at the end: S + 1, one for the client. (First written with any_holder, and a twin
# with it off that recomputed from the start)
set(ANY_HOLDER --stages 3 --P 1 --replicas 2 --spares 5 --store 2 --prompt 7 --n-gen 1000
    --set checkpoint_every=1000 --set steps_kept=2000 --fault kill:5@0.5 --fault kill:8@0.5 --fault kill:4@0.5
    --fault restart:2@0.5-60 --fault restart:7@0.5-90 --fault "cut:1,10|3@21.1-60" --fault restart:3@120-121
    --fault kill:0@140 --fault kill:6@140 --fault kill:2@150)
add_test(NAME simulation-any-holder COMMAND simulate ${ANY_HOLDER})
# every feature that only saves time switched off (docs/protocol.md, Settings): nothing pushed, every value pulled; no
# slices, no parity, no partial sums kept before their all-reduce, no whole state from a node of the shard, no question
# through a third node, no catch-up hint, the client asking nobody of a silent node. 3 stages of 2 shards, two nodes a
# shard, 1% loss, a node down from 8 s to 15 s and another killed at 12 s: the request still ends with the reference's
# tokens, every shard's state bit for bit, only later
set(ALL_OFF --stages 3 --P 2 --replicas 2 --spares 2 --store 2 --prompt 12 --n-gen 24 --loss 0.01
    --set checkpoint_every=4 --set pushers=0 --set slices=off --set parity=off --set early_partials_kb=0
    --set state_transfer=off --set relay=off --set catch_up_hint=off --set ask_neighbours=off
    --fault restart:3@8-15 --fault kill:4@12)
add_test(NAME simulation-all-off COMMAND simulate ${ALL_OFF})
